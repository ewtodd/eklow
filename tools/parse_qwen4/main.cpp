// eklow-parse-qwen4: Qwen 4 35B-A3B's output parser from the command line.
//
//   eklow-parse-qwen4 GGUF < TURNS > RESULTS
//     TURNS: one JSON object per line: {"request": an OpenAI chat request, "ids": [token ids, fed one at a time],
//            "feed_only": bool (no finish() at the end)};
//     RESULTS: one JSON object per line: "message" (reasoning, content, tool calls with name and arguments text), "errors"
//            (what llama.cpp would have raised), "streamed" (what the deltas carried: text and calls), "deltas" (per token:
//            the characters of reasoning and content, and the calls delivered with it).
#include <cstdio>
#include <iostream>
#include <string>

#include "core/json.hpp"
#include "core/json_value.hpp"
#include "model/gguf.hpp"
#include "text/chat_inkling.hpp"
#include "text/chat_qwen4.hpp"
#include "text/output_parser_qwen4.hpp"
#include "text/tokenizer_qwen.hpp"

using namespace eklow;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: eklow-parse-qwen4 GGUF < TURNS > RESULTS\n");
    return 2;
  }
  try {
    auto f = gguf::File::open(argv[1]);
    auto tok = text::QwenTokenizer::from_gguf(f);
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
      json::Writer w(false);
      try {
        const json::Value turn = json::parse(line);
        const text::Qwen4Chat chat = text::render_qwen4_request(text::parse_llama_json_raw(json::dump(*turn.find("request"))));
        std::vector<text::QwenTokenizer::Piece> gp;
        for (const auto& p : chat.generation_parts) gp.push_back({p.text, !p.input});
        const std::vector<int32_t> gen_ids = tok.encode(gp);
        text::Qwen4OutputParser parser(tok, chat.mode, gen_ids, chat.continuation);
        std::vector<int32_t> ids;
        for (const auto& v : turn.find("ids")->items()) ids.push_back(int32_t(std::stoll(v.int_digits())));
        const auto* fo = turn.find("feed_only");
        const bool feed_only = fo && fo->as_bool();
        std::string reasoning, content;
        std::vector<text::ToolCall> calls;
        json::Writer deltas(false), diffs(false);
        deltas.begin_array();
        diffs.begin_array();
        auto take = [&](const text::OutputDelta& d) {
          reasoning += d.reasoning;
          content += d.content;
          for (const auto& c : d.tool_calls) calls.push_back(c);
          diffs.begin_array();
          for (const auto& x : parser.last_diffs()) {
            diffs.begin_object();
            if (!x.reasoning.empty()) diffs.kv("reasoning_content", x.reasoning);
            if (!x.content.empty()) diffs.kv("content", x.content);
            if (x.tool_call_index >= 0) {
              diffs.kv("tool_call_index", int64_t(x.tool_call_index));
              if (!x.name.empty()) diffs.kv("name", x.name);
              if (!x.arguments.empty()) diffs.kv("arguments", x.arguments);
            }
            diffs.end_object();
          }
          diffs.end_array();
          deltas.begin_object().kv("reasoning", d.reasoning).kv("content", d.content).kv("calls", int64_t(d.tool_calls.size())).end_object();
        };
        const text::Qwen4Message before = parser.message();
        for (size_t i = 0; i < ids.size(); ++i) {
          if (i + 1 == ids.size() && !feed_only) take(parser.finish_with(ids[i]));
          else take(parser.push(ids[i]));
        }
        if (ids.empty() && !feed_only) take(parser.finish());
        deltas.end_array();
        diffs.end_array();
        const auto& m = parser.message();
        w.begin_object().key("message").begin_object().kv("reasoning", m.reasoning).kv("content", m.content).key("tool_calls").begin_array();
        for (const auto& c : m.calls) w.begin_object().kv("name", c.name).kv("arguments", c.arguments).end_object();
        w.end_array().end_object();
        w.key("prefilled").begin_object().kv("reasoning", before.reasoning).kv("content", before.content).kv("calls", int64_t(before.calls.size())).end_object();
        w.key("streamed").begin_object().kv("reasoning", reasoning).kv("content", content).key("tool_calls").begin_array();
        for (const auto& c : calls) w.begin_object().kv("name", c.name).kv("arguments", c.arguments_text).kv("truncated", c.truncated).end_object();
        w.end_array().end_object();
        w.key("errors").begin_array();
        for (const auto& e : parser.errors()) w.value(e);
        w.end_array().key("deltas").raw(deltas.str()).key("llama_deltas").raw(diffs.str()).end_object();
      } catch (const std::exception& e) {
        w = json::Writer(false);
        w.begin_object().kv("error", std::string(e.what())).end_object();
      }
      std::cout << w.str() << '\n';
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "eklow-parse-qwen4: %s\n", e.what());
    return 1;
  }
  return 0;
}
