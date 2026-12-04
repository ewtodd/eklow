#include "text/output_parser_qwen4.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <optional>

#include "core/json.hpp"
#include "text/tool_schema_qwen4.hpp"

namespace eklow::text {

namespace {

using peg::P;

// The chat builder's tags (common/chat-peg-parser.h)
constexpr const char* kReasoning = "reasoning";
constexpr const char* kContent = "content";
constexpr const char* kTool = "tool";
constexpr const char* kToolOpen = "tool-open";
constexpr const char* kToolClose = "tool-close";
constexpr const char* kToolName = "tool-name";
constexpr const char* kToolArgs = "tool-args";
constexpr const char* kToolArg = "tool-arg";
constexpr const char* kToolArgOpen = "tool-arg-open";
constexpr const char* kToolArgClose = "tool-arg-close";
constexpr const char* kToolArgName = "tool-arg-name";
constexpr const char* kToolArgValue = "tool-arg-value";
constexpr const char* kToolArgStringValue = "tool-arg-string-value";

struct Chat : peg::Builder {
  using peg::Builder::Builder;
  P reasoning(const P& p) { return tag(kReasoning, p); }
  P content(const P& p) { return tag(kContent, p); }
  P tool(const P& p) { return tag(kTool, p); }
  P tool_open(const P& p) { return atomic(tag(kToolOpen, p)); }
  P tool_close(const P& p) { return atomic(tag(kToolClose, p)); }
  P tool_name(const P& p) { return atomic(tag(kToolName, p)); }
  P tool_args(const P& p) { return tag(kToolArgs, p); }
  P tool_arg(const P& p) { return tag(kToolArg, p); }
  P tool_arg_open(const P& p) { return atomic(tag(kToolArgOpen, p)); }
  P tool_arg_close(const P& p) { return atomic(tag(kToolArgClose, p)); }
  P tool_arg_name(const P& p) { return atomic(tag(kToolArgName, p)); }
  P tool_arg_string_value(const P& p) { return tag(kToolArgStringValue, p); }
  P tool_arg_json_value(const P& p) { return tag(kToolArgValue, p); }

  // Matches every parser exactly once, in any order (COMMON_CHAT_MAX_PERMUTE = 6).
  P permute(const std::string& prefix, const std::vector<P>& parsers) {
    if (parsers.empty()) return eps();
    if (parsers.size() == 1 || parsers.size() > 6) return sequence(parsers);
    std::map<uint32_t, P> rules;
    std::function<P(uint32_t)> remaining_of;
    remaining_of = [&](uint32_t remaining) -> P {
      if (remaining == 0) return eps();
      auto cached = rules.find(remaining);
      if (cached != rules.end()) return cached->second;
      P alternatives = choice();
      for (size_t i = 0; i < parsers.size(); ++i) {
        const uint32_t bit = 1u << i;
        if (remaining & bit) {
          P rest = remaining_of(remaining & ~bit);
          alternatives |= parsers[i] + rest;
        }
      }
      P r = rule(prefix + "-" + std::to_string(remaining), alternatives);
      return rules.emplace(remaining, r).first->second;
    };
    return remaining_of((1u << parsers.size()) - 1);
  }
};

}  // namespace

std::unordered_map<std::string, int32_t> qwen4_specials(const QwenTokenizer& tok) {
  std::unordered_map<std::string, int32_t> out;
  for (int32_t id : tok.special_ids()) {
    const std::string& piece = tok.piece(id);
    if (piece.rfind("[PAD", 0) == 0) continue;  // the unused tokens that fill the head's width
    out.emplace(piece, id);
  }
  return out;
}

// common/parsers/qwen3-coder.cpp, for a template that mentions <think> and whose off prompt ends "<think></think>" (Qwen 4's)
peg::Arena build_qwen4_arena(const std::unordered_map<std::string, int32_t>& specials, const Qwen4Mode& mode) {
  Chat p(specials);
  const bool extract_reasoning = mode.extract_reasoning;

  P generation_prompt = p.literal("<|im_start|>assistant\n");

  // The template strips the newline before </think>, so leave it out of the reasoning
  P think_end = (p.literal("\n") + p.token("</think>")) | p.token("</think>");
  P think_body = p.until(think_end | p.token("<tool_call>"));
  P think_close = think_end | p.peek(p.token("<tool_call>"));

  P reasoning_extracted = p.optional(p.token("<think>") + p.space() + p.reasoning(think_body) + think_close);
  P reasoning_skipped = p.optional(p.token("<think>") + p.space() + think_body + think_close);

  P reasoning = p.eps();
  if (extract_reasoning) reasoning = reasoning_extracted;

  if (mode.has_response_format()) {
    if (!extract_reasoning) reasoning = reasoning_skipped;
    auto doc = schema_from_json(mode.response_schema);
    P json = p.json();
    P schema = p.schema(json, "response-format", doc, *doc->root);
    p.set_root(generation_prompt + (reasoning << p.content(schema)));
    return p.build();
  }

  if (mode.use_tools()) {
    P arg_close = p.tool_arg_close(p.literal("\n</parameter>\n"));
    P arg_string = p.rule("xml-arg-string", p.through(p.tool_arg_string_value(p.until("\n</parameter>\n")), arg_close));

    const int min_calls = mode.tool_choice == Qwen4ToolChoice::Required ? 1 : 0;
    P more = mode.parallel_tool_calls ? p.zero_or_more(p.ref("tool-call")) : p.eps();
    P starts = p.token("<tool_call>");
    P tool_calls = p.choice();
    P tool_choice = p.choice();

    for (size_t tool_index = 0; tool_index < mode.tools.size(); ++tool_index) {
      const Qwen4Tool& tool = mode.tools[tool_index];
      // (llama.cpp's foreach_function does not look at tool_choice's allowed names: every tool is in the parser)

      std::vector<P> required_args, optional_args;
      auto doc = schema_from_json(tool.parameters);  // foreach_parameter
      if (doc->root->kind == SchemaNode::Object) {
        const auto& props = doc->root->properties;
        for (size_t param_index = 0; param_index < props.size(); ++param_index) {
          const auto& param = props[param_index];
          const std::string rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

          P name_p = p.tool_arg_name(p.literal(param.name));
          P arg_open = p.tool_arg_open(("<parameter=" + name_p) + ">\n");

          const auto types = param.schema->value_types();
          P arg_value = p.eps();
          if (!types.has(SchemaNode::TString)) {
            P json = p.json();
            P schema = p.schema(json, rule_name + "-schema", doc, *param.schema);
            arg_value = p.tool_arg_json_value(schema) + arg_close;
          } else if (types.is_only(SchemaNode::TString)) {
            arg_value = arg_string;
          } else {
            // The string alternative accepts any text, so the grammar only keeps the raw string rule. The parser still
            // tries the JSON alternatives first to type the value.
            P json_value = p.choice();
            if (types.has(SchemaNode::TObject)) json_value |= p.json_object();
            if (types.has(SchemaNode::TArray)) json_value |= p.json_array();
            if (types.has(SchemaNode::TNumber) || types.has(SchemaNode::TInteger)) json_value |= p.json_number();
            if (types.has(SchemaNode::TBoolean)) json_value |= p.json_bool();
            if (types.has(SchemaNode::TNull)) json_value |= p.json_null();
            arg_value = p.gbnf(p.atomic(p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
          }
          P arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));
          (param.required ? required_args : optional_args).push_back(arg_rule);
        }
      }

      // Accept required arguments in any order, as Qwen does not always adhere to the order provided.
      P args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
      if (!optional_args.empty()) args = args + p.zero_or_more(p.choice(optional_args));

      P opener = p.tool_open("<function=" + p.tool_name(p.literal(tool.name)) + ">");
      P body = p.literal("\n") + p.tool_args(args) + p.tool_close(p.literal("</function>\n"));

      tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(opener + body));
    }

    P tool_call_body = tool_choice + p.token("</tool_call>") + p.space();
    p.rule("tool-call", p.token("<tool_call>") + p.literal("\n") + tool_call_body);

    tool_calls |= p.trigger_rule("tool-calls", p.token("<tool_call>"), p.literal("\n") + tool_call_body + more);

    // The templates separate content from the tool calls with one or two newlines, stop the content before them
    P content_end = (p.literal("\n\n") + starts) | (p.literal("\n") + starts) | starts;

    p.set_root(generation_prompt + (reasoning << p.content(p.until(content_end)) << p.repeat(tool_calls, min_calls, 1)));
    return p.build();
  }

  p.set_root(generation_prompt + (reasoning << p.content(p.rest())));
  return p.build();
}

// ---- the message mapper (common_chat_peg_mapper) --------------------------------------------------------------------------

namespace {

std::string_view trim_trailing_space(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
  return sv;
}
std::string_view trim_leading_space(std::string_view sv, int max) {
  int count = 0;
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
    if (max != -1 && count >= max) break;
    sv.remove_prefix(1);
    ++count;
  }
  return sv;
}
std::string_view trim(std::string_view sv) { return trim_trailing_space(trim_leading_space(sv, 1)); }

int json_brace_depth(const std::string& s) {
  int depth = 0;
  bool in_string = false, escaped = false;
  for (char c : s) {
    if (escaped) {
      escaped = false;
      continue;
    }
    if (c == '\\' && in_string) {
      escaped = true;
      continue;
    }
    if (c == '"') {
      in_string = !in_string;
      continue;
    }
    if (!in_string) {
      if (c == '{') ++depth;
      else if (c == '}') --depth;
    }
  }
  return depth;
}

// nlohmann's UTF-8 check (Hoehrmann): valid sequences only, no overlongs, surrogates or code points above U+10FFFF
bool valid_utf8(std::string_view s, size_t* bad) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = s[i];
    size_t n = 0;
    uint32_t cp = 0, lo = 0;
    if (c < 0x80) {
      ++i;
      continue;
    } else if (c >= 0xC2 && c <= 0xDF) {
      n = 2, cp = c & 0x1f, lo = 0x80;
    } else if (c >= 0xE0 && c <= 0xEF) {
      n = 3, cp = c & 0x0f, lo = 0x800;
    } else if (c >= 0xF0 && c <= 0xF4) {
      n = 4, cp = c & 0x07, lo = 0x10000;
    } else {
      *bad = i;
      return false;
    }
    if (i + n > s.size()) {
      *bad = s.size() - 1;
      return false;
    }
    for (size_t k = 1; k < n; ++k) {
      const unsigned char d = s[i + k];
      if ((d & 0xC0) != 0x80) {
        *bad = i + k;
        return false;
      }
      cp = (cp << 6) | (d & 0x3f);
    }
    if (cp < lo || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      *bad = i + 1;
      return false;
    }
    i += n;
  }
  return true;
}

// ordered_json(s).dump() without the quotes: control characters as \u00xx, nothing else beyond the usual escapes
std::string escape_json_string_inner(const std::string& s) {
  size_t bad;
  if (!valid_utf8(s, &bad)) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "%02X", static_cast<unsigned char>(s[bad]));
    throw std::runtime_error("[json.exception.type_error.316] invalid UTF-8 byte at index " + std::to_string(bad) + ": 0x" + buf);
  }
  std::string o;
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned char>(c));
          o += buf;
        } else {
          o += c;
        }
    }
  }
  return o;
}

// Python-style single-quoted strings and literals to JSON
std::string normalize_quotes_to_json(const std::string& input) {
  std::string result;
  result.reserve(input.size() + 16);
  bool in_single = false, in_double = false;
  auto is_word = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
  for (size_t i = 0; i < input.size(); ++i) {
    char c = input[i];
    if (c == '\\' && i + 1 < input.size()) {
      char next = input[i + 1];
      if (in_single) {
        if (next == '\'') {
          result += '\'';
          ++i;
          continue;
        }
        if (next == '"') {
          result += "\\\"";
          ++i;
          continue;
        }
        result += c;
        result += next;
        ++i;
        continue;
      }
      if (in_double) {
        result += c;
        result += next;
        ++i;
        continue;
      }
      result += c;
      continue;
    }
    if ((in_single || in_double) && static_cast<unsigned char>(c) < 0x20) {
      result += escape_json_string_inner(std::string(1, c));
      continue;
    }
    if (c == '"') {
      if (in_single) {
        result += "\\\"";
      } else {
        in_double = !in_double;
        result += c;
      }
    } else if (c == '\'') {
      if (in_double) {
        result += c;
      } else if (in_single) {
        in_single = false;
        result += '"';
      } else {
        in_single = true;
        result += '"';
      }
    } else if (!in_single && !in_double && (c == 'T' || c == 'F' || c == 'N') && (i == 0 || !is_word(input[i - 1]))) {
      static const std::pair<std::string_view, std::string_view> literals[] = {{"True", "true"}, {"False", "false"}, {"None", "null"}};
      size_t n = 0;
      while (i + n < input.size() && is_word(input[i + n])) ++n;
      std::string_view token(input.data() + i, n);
      bool matched = false;
      for (const auto& [py, js] : literals) {
        if (py.substr(0, n) == token) {
          result += js.substr(0, n);
          i += n - 1;
          matched = true;
          break;
        }
      }
      if (!matched) result += c;
    } else {
      result += c;
    }
  }
  return result;
}

struct Mapper {
  Qwen4Message& result;
  const peg::Context& ctx;
  std::optional<Qwen4Message::Call> pending;
  enum class Cur { None, Pending, Result } cur = Cur::None;
  size_t cur_index = 0;
  int arg_count = 0;
  bool closing_quote_pending = false;
  std::string args_buffer;
  size_t closed = 0;  // calls whose tool-close was seen with a name

  Mapper(Qwen4Message& r, const peg::Context& c) : result(r), ctx(c) {}

  Qwen4Message::Call* current() {
    if (cur == Cur::Pending) return pending ? &*pending : nullptr;
    if (cur == Cur::Result) return &result.calls[cur_index];
    return nullptr;
  }
  std::string& args_target() {
    Qwen4Message::Call* t = current();
    return (t && !t->name.empty()) ? t->arguments : args_buffer;
  }

  void from_ast(const peg::ParseResult& r) {
    ctx.visit(r, [this](const peg::AstNode& n) { map(n); });
    if (pending && !pending->name.empty()) {
      if (!args_buffer.empty()) pending->arguments = args_buffer;
      if (closing_quote_pending && !pending->arguments.empty()) pending->arguments += "\"";
      result.calls.push_back(*pending);
      pending.reset();
    }
    if (!result.reasoning.empty()) {
      bool ws = true;
      for (char c : result.reasoning)
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
          ws = false;
          break;
        }
      if (ws) result.reasoning.clear();
    }
  }

  void map(const peg::AstNode& node) {
    const std::string& tag = node.tag;
    const std::string_view text = node.start < ctx.input.size() ? std::string_view(ctx.input).substr(node.start, node.end - node.start) : std::string_view();
    if (tag == kReasoning) result.reasoning += ctx.sanitized_text(node);
    if (tag == kContent) result.content += ctx.sanitized_text(node);

    const bool is_tool_open = tag == kToolOpen, is_tool_close = tag == kToolClose, is_tool_name = tag == kToolName;
    const bool is_tool_args = tag == kToolArgs, is_arg_open = tag == kToolArgOpen, is_arg_close = tag == kToolArgClose;
    const bool is_arg_name = tag == kToolArgName, is_arg_value = tag == kToolArgValue, is_arg_string_value = tag == kToolArgStringValue;

    if (is_tool_open) {
      pending = Qwen4Message::Call();
      cur = Cur::Pending;
      arg_count = 0;
      args_buffer.clear();
      closing_quote_pending = false;
    }
    if (is_tool_name && current()) {
      Qwen4Message::Call* t = current();
      t->name = std::string(trim_trailing_space(text));
      if (!args_buffer.empty()) {
        t->arguments = args_buffer;
        args_buffer.clear();
      } else if (t->arguments.empty()) {
        t->arguments = "{";
      }
      if (pending) {
        result.calls.push_back(*pending);
        pending.reset();
        cur = Cur::Result;
        cur_index = result.calls.size() - 1;
      }
    }
    if (is_tool_args && current()) {
      auto t = trim_trailing_space(text);
      if (!t.empty() && t.front() == '{') args_target() = std::string(t);
    }
    if (is_arg_open) closing_quote_pending = false;
    if (is_arg_name && current()) {
      std::string entry;
      if (arg_count > 0) entry = ",";
      entry += "\"" + escape_json_string_inner(std::string(trim(text))) + "\":";
      ++arg_count;
      std::string& target = args_target();
      if (target.empty()) target = "{";
      target += entry;
    }
    if ((is_arg_value || is_arg_string_value) && current()) {
      std::string value_content = ctx.sanitized_text(node);
      std::string to_add;
      if (value_content.empty() && is_arg_string_value) {
        to_add = "\"";
        closing_quote_pending = true;
      } else if (!value_content.empty() && is_arg_string_value) {
        if (!closing_quote_pending) {
          to_add = "\"";
          closing_quote_pending = true;
        }
        to_add += escape_json_string_inner(value_content);
      } else if (!value_content.empty()) {
        to_add += normalize_quotes_to_json(value_content);
      }
      args_target() += to_add;
    }
    if (is_arg_close && current()) {
      if (closing_quote_pending) {
        args_target() += "\"";
        closing_quote_pending = false;
      }
    }
    if (is_tool_close && current()) {
      Qwen4Message::Call* t = current();
      if (t->name.empty() && !args_buffer.empty()) {
        t->arguments = args_buffer;
        args_buffer.clear();
      }
      if (closing_quote_pending) {
        t->arguments += "\"";
        closing_quote_pending = false;
      }
      for (int d = json_brace_depth(t->arguments); d > 0; --d) t->arguments += "}";
      if (pending) {
        if (!t->name.empty()) {
          result.calls.push_back(*pending);
          ++closed;
        }
        pending.reset();
        cur = Cur::None;
      } else if (cur == Cur::Result) {
        ++closed;
      }
    }
  }
};

}  // namespace

// ---- the session -------------------------------------------------------------------------------------------------------

Qwen4OutputParser::Qwen4OutputParser(const QwenTokenizer& tok, const Qwen4Mode& mode, std::span<const int32_t> generation_ids, bool continued)
    : tok_(tok), mode_(mode), arena_(build_qwen4_arena(qwen4_specials(tok), mode)) {
  im_end_ = tok.id("<|im_end|>");
  endoftext_ = tok.id("<|endoftext|>");
  for (int32_t id : generation_ids) {
    const std::string b = tok.bytes(id);
    if (b.empty()) continue;
    tokens_.push_back(id);
    tokens_.resize(tokens_.size() + b.size() - 1, peg::kNullToken);
    input_ += b;
  }
  if (continued) {
    try {
      result_ = parse(true, &closed_);
    } catch (const std::exception&) {
    }
  }
  sent_ = result_;
  delivered_reasoning_ = result_.reasoning;
  delivered_content_ = result_.content;
  delivered_calls_ = result_.calls.size();
}

Qwen4Message Qwen4OutputParser::parse(bool partial, size_t* closed) {
  peg::Context ctx;
  ctx.input = input_;
  ctx.tokens = tokens_;
  ctx.lenient = true;
  ctx.complete = !partial;
  peg::ParseResult r = peg::parse(arena_, ctx);
  Qwen4Message msg;
  if (r.fail()) {
    if (partial && r.end > 0) {
      Mapper m{msg, ctx};
      m.from_ast(r);
      *closed = m.closed;
      return msg;
    }
    throw std::runtime_error("The model produced output that does not match the expected peg-native format");
  }
  Mapper m{msg, ctx};
  m.from_ast(r);
  *closed = m.closed;
  return msg;
}

namespace {

// llama.cpp's string_diff: false where it throws
bool diff_ok(const std::string& last, const std::string& cur) {
  if (last.empty()) return true;
  if (cur.compare(0, last.size(), last) == 0) return true;
  return last.compare(0, cur.size(), cur) == 0;
}

}  // namespace

bool Qwen4OutputParser::diff_throws(const Qwen4Message& prv, const Qwen4Message& now) const {
  if (prv.reasoning != now.reasoning && !diff_ok(prv.reasoning, now.reasoning)) return true;
  if (prv.content != now.content && !diff_ok(prv.content, now.content)) return true;
  if (now.calls.size() < prv.calls.size()) return true;
  if (!prv.calls.empty()) {
    const size_t idx = prv.calls.size() - 1;
    const auto& pref = prv.calls[idx];
    const auto& newf = now.calls[idx];
    if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty() && newf.name.compare(0, pref.name.size(), pref.name) != 0) return true;
    if (!diff_ok(pref.arguments, newf.arguments)) return true;
  }
  return false;
}

OutputDelta Qwen4OutputParser::advance(bool last) {
  OutputDelta d;
  diffs_.clear();
  if (failed_) return d;
  Qwen4Message now;
  size_t closed = 0;
  try {
    now = parse(!last, &closed);
  } catch (const std::exception& e) {
    errors_.push_back(e.what());
    failed_ = true;
    d.errors.push_back(e.what());
    return d;
  }
  Qwen4Message next = result_;
  size_t next_closed = closed_;
  if (!now.empty()) {
    next = std::move(now);
    next_closed = closed;
  }
  if (diff_throws(sent_, next)) {
    errors_.push_back("Invalid diff");
    failed_ = true;
    d.errors.push_back("Invalid diff");
    return d;
  }
  // llama.cpp's compute_diffs(prev, now)
  diffs_.clear();
  {
    auto sdiff = [](const std::string& l, const std::string& c) { return l.empty() ? c : c.compare(0, l.size(), l) == 0 ? c.substr(l.size()) : std::string(); };
    if (sent_.reasoning != next.reasoning) diffs_.push_back({sdiff(sent_.reasoning, next.reasoning), "", -1, "", "", ""});
    if (sent_.content != next.content) diffs_.push_back({"", sdiff(sent_.content, next.content), -1, "", "", ""});
    if (!sent_.calls.empty()) {
      const size_t idx = sent_.calls.size() - 1;
      const auto& pref = sent_.calls[idx];
      const auto& newf = next.calls[idx];
      const std::string ad = sdiff(pref.arguments, newf.arguments);
      if (!ad.empty() || pref.id != newf.id || pref.name != newf.name) {
        Qwen4Diff x;
        x.tool_call_index = long(idx);
        if (pref.id != newf.id || pref.name != newf.name) x.name = newf.name, x.id = newf.id;
        x.arguments = ad;
        diffs_.push_back(x);
      }
    }
    for (size_t idx = sent_.calls.size(); idx < next.calls.size(); ++idx) {
      Qwen4Diff x;
      x.tool_call_index = long(idx);
      x.name = next.calls[idx].name;
      x.arguments = next.calls[idx].arguments;
      x.id = next.calls[idx].id;
      diffs_.push_back(x);
    }
  }
  result_ = std::move(next);
  closed_ = next_closed;
  // the new text since the last delta: never taken back, so a partial parse that shrinks (a delimiter that began and did not
  // finish) does not make the next delta repeat it
  auto fresh = [](const std::string& now, std::string& delivered) {
    if (now.size() > delivered.size() && now.compare(0, delivered.size(), delivered) == 0) {
      std::string d = now.substr(delivered.size());
      delivered = now;
      return d;
    }
    return std::string();
  };
  d.reasoning = fresh(result_.reasoning, delivered_reasoning_);
  d.content = fresh(result_.content, delivered_content_);
  const size_t limit = last ? result_.calls.size() : std::min(closed_, result_.calls.size());
  for (; delivered_calls_ < limit; ++delivered_calls_) {
    const auto& c = result_.calls[delivered_calls_];
    ToolCall t;
    t.name = c.name;
    t.arguments_text = c.arguments;
    try {
      json::Value v = json::parse(c.arguments);
      t.arguments = v.is_object() ? v : json::Value::object();
    } catch (const std::exception&) {
      t.arguments = json::Value::object();
    }
    t.truncated = delivered_calls_ >= closed_;
    d.tool_calls.push_back(std::move(t));
  }
  sent_ = result_;
  return d;
}

OutputDelta Qwen4OutputParser::push(int32_t id) {
  if (failed_ || finished_) return {};
  const std::string b = tok_.bytes(id);
  if (!b.empty()) {
    tokens_.push_back(id);
    tokens_.resize(tokens_.size() + b.size() - 1, peg::kNullToken);
    input_ += b;
  }
  return advance(false);
}

OutputDelta Qwen4OutputParser::finish() {
  if (failed_ || finished_) return {};
  finished_ = true;
  return advance(true);
}

OutputDelta Qwen4OutputParser::finish_with(int32_t id) {
  if (failed_ || finished_) return {};
  const std::string b = tok_.bytes(id);
  if (!b.empty()) {
    tokens_.push_back(id);
    tokens_.resize(tokens_.size() + b.size() - 1, peg::kNullToken);
    input_ += b;
  }
  finished_ = true;
  return advance(true);
}

}  // namespace eklow::text
