// Qwen 4 35B-A3B's /v1/chat/completions request: the body rendered by the ported template with llama-server's request handling
// (text/chat_qwen4: render_qwen4_request), tokenized with request text never read as special tokens, and the generation settings
// as llama-server takes them. The response is built by the Gemma server's ChatResponse (serve/openai_gemma4.hpp).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/json_value.hpp"
#include "serve/openai_gemma4.hpp"
#include "serve/sampler.hpp"
#include "text/qwen4_mode.hpp"
#include "text/tokenizer_qwen.hpp"

namespace eklow::serve::qwen4 {

using gemma4::ApiError;

struct ChatDefaults {
  SamplingParams sampling;  // what a request leaves out (llama.cpp's, then the GGUF's, else Qwen's thinking mode)
};

struct ChatRequest {
  std::string model;
  std::vector<int32_t> prompt;
  std::vector<int32_t> prefill;  // the ids of the assistant turn's opening as the prompt ends with them (the parser reads them first)
  bool continuation = false;     // the request continues its final message
  text::Qwen4Mode mode;
  std::string grammar;           // llama-server's GBNF for the request (tools, response format); empty: none
  SamplingParams sampling;
  int64_t max_tokens = 0;
  bool prefill_only = false;     // max_tokens (or max_completion_tokens) 0: the prompt into a slot, nothing generated
  std::vector<std::string> stop;
  bool stream = false, include_usage = false;
};

// `body` as text::parse_llama_json reads it. Throws ApiError (400) for what llama-server refuses or the template raises
// (reasoning efforts other than xhigh, high, low and off included).
ChatRequest parse_chat(const json::Value& body, const text::QwenTokenizer& tok, const ChatDefaults& d);

}  // namespace eklow::serve::qwen4
