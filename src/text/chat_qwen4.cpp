#include "text/chat_qwen4.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <optional>

#include "text/chat_inkling.hpp"  // llama_json, parse_llama_json: llama.cpp's JSON reader, shared
#include "text/grammar_text_qwen4.hpp"
#include "text/output_parser_qwen4.hpp"
#include "text/pyfmt.hpp"

namespace eklow::text {

namespace {

using json::Value;
// A value as the template sees it: nullptr is Jinja's Undefined (a missing key), which differs from None (JSON null).
using V = const Value*;

V sub(V obj, std::string_view key) { return obj && obj->is_object() ? obj->find(key) : nullptr; }
bool truthy(V v) { return v && v->truthy(); }
bool eq(V v, std::string_view s) { return v && v->is_string() && v->as_string() == s; }

// A string that remembers which of its parts came from the request.
class Out {
 public:
  void lit(std::string_view s) { add(s, false); }
  void in(std::string_view s) { add(s, true); }
  void add(std::string_view s, bool input) {
    if (s.empty()) return;
    if (!parts.empty() && parts.back().input == input) parts.back().text += s;
    else parts.push_back({std::string(s), input});
  }
  void append(const Out& o) {
    for (const auto& p : o.parts) add(p.text, p.input);
  }
  std::vector<ChatPart> parts;
};

// ---- tojson as llama.cpp's engine writes it: json.dumps(ensure_ascii=False), ", " and ": " ------------------------------

void quote(std::string& o, std::string_view s) {
  o += '"';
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
  o += '"';
}

void dump(std::string& o, const Value& v, int level) {
  switch (v.kind()) {
    case Value::Kind::Null: o += "null"; break;
    case Value::Kind::Bool: o += v.as_bool() ? "true" : "false"; break;
    case Value::Kind::Int: o += v.int_digits(); break;
    case Value::Kind::Float: {
      const double d = v.as_double();
      o += std::isnan(d) ? "NaN" : std::isinf(d) ? (d < 0 ? "-Infinity" : "Infinity") : py::float_repr(d);
      break;
    }
    case Value::Kind::String: quote(o, v.as_string()); break;
    case Value::Kind::Array: {
      if (level >= 128) throw ChatError("value is nested more than 128 levels deep");
      o += '[';
      bool first = true;
      for (const auto& x : v.items()) {
        if (!first) o += ", ";
        first = false;
        dump(o, x, level + 1);
      }
      o += ']';
      break;
    }
    case Value::Kind::Object: {
      if (level >= 128) throw ChatError("value is nested more than 128 levels deep");
      o += '{';
      bool first = true;
      for (const auto& [k, x] : v.members()) {
        if (!first) o += ", ";
        first = false;
        quote(o, k);
        o += ": ";
        dump(o, x, level + 1);
      }
      o += '}';
      break;
    }
  }
}

std::string tojson(const Value& v) {
  std::string o;
  dump(o, v, 0);
  return o;
}

// std::to_string(double) with the trailing zeros taken off but one: how llama.cpp's engine prints a float with `~`.
std::string float_text(double d) {
  std::string out = std::to_string(d);
  out.erase(out.find_last_not_of('0') + 1);
  if (out.back() == '.') out.push_back('0');
  return out;
}

// repr of an element inside an array printed with `~`: strings in single quotes.
std::string repr(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::Null: return "None";
    case Value::Kind::Bool: return v.as_bool() ? "True" : "False";
    case Value::Kind::Int: return v.int_digits();
    case Value::Kind::Float: return float_text(v.as_double());
    case Value::Kind::String: {
      const std::string& s = v.as_string();
      if (s.find('\'') != std::string::npos) return tojson(v);
      return "'" + s + "'";
    }
    case Value::Kind::Array: {
      std::string o = "[";
      bool first = true;
      for (const auto& x : v.items()) {
        if (!first) o += ", ";
        first = false;
        o += repr(x);
      }
      return o + "]";
    }
    case Value::Kind::Object: {
      std::string o = "{";
      bool first = true;
      for (const auto& [k, x] : v.members()) {
        if (!first) o += ", ";
        first = false;
        o += repr(Value::string(k)) + ": " + repr(x);
      }
      return o + "}";
    }
  }
  return "";
}

// {{ x }} / `~` of a value in llama.cpp's engine.
std::string jstr(V v) {
  if (!v) return "";
  if (v->is_string()) return v->as_string();
  return repr(*v);
}

// Python's str.strip over the whole string, keeping which parts came from the request.
std::string trim(const std::string& s) { return py::strip(s); }

// ---- the template -----------------------------------------------------------------------------------------------------

bool is_effort(V v) {
  return v && v->is_string() &&
         (v->as_string() == "xhigh" || v->as_string() == "high" || v->as_string() == "low" || v->as_string() == "off");
}

// The macro render_content(content): text parts and strings joined with nothing between. Types other than text raise.
std::string render_content(V content) {
  if (!content) return "";  // Undefined: neither string, iterable nor `is not none`... prints as nothing
  if (content->is_string()) return content->as_string();
  if (content->is_array()) {
    std::string out;
    for (const auto& item : content->items()) {
      if (item.is_string()) {
        out += item.as_string();
        continue;
      }
      V type = sub(&item, "type");
      if (eq(type, "text")) {
        V t = sub(&item, "text");
        // `item.get('text', '') | default('', true)`: a missing, null or empty text is ''
        out += t && t->truthy() ? jstr(t) : std::string();
      } else if (eq(type, "image") || eq(type, "image_url")) {
        out += "<|vision_start|><|image_pad|><|vision_end|>";
      } else if (eq(type, "video") || eq(type, "video_url")) {
        out += "<|vision_start|><|video_pad|><|vision_end|>";
      } else if (eq(type, "audio") || eq(type, "audio_url")) {
        out += "<|audio_start|><|audio_pad|><|audio_end|>";
      } else {
        throw ChatError("Unexpected content part type " + (type ? jstr(type) : std::string("None")) +
                        ". Supported types are text, image, image_url, video, video_url, audio and audio_url.");
      }
    }
    return out;
  }
  if (content->is_object()) return "";  // a mapping: not iterable-and-not-mapping, but `is not none`: tojson (never reached)
  if (content->is_null()) return "";
  return tojson(*content);
}

}  // namespace

const std::unordered_map<std::string, int32_t>& qwen4_default_specials() {
  static const std::unordered_map<std::string, int32_t> m = {
      {"<|endoftext|>", 248044}, {"<|im_start|>", 248045}, {"<|im_end|>", 248046}, {"<|object_ref_start|>", 248047},
      {"<|object_ref_end|>", 248048}, {"<|box_start|>", 248049}, {"<|box_end|>", 248050}, {"<|quad_start|>", 248051},
      {"<|quad_end|>", 248052}, {"<|vision_start|>", 248053}, {"<|vision_end|>", 248054}, {"<|vision_pad|>", 248055},
      {"<|image_pad|>", 248056}, {"<|video_pad|>", 248057}, {"<tool_call>", 248058}, {"</tool_call>", 248059},
      {"<|fim_prefix|>", 248060}, {"<|fim_middle|>", 248061}, {"<|fim_suffix|>", 248062}, {"<|fim_pad|>", 248063},
      {"<|repo_name|>", 248064}, {"<|file_sep|>", 248065}, {"<tool_response>", 248066}, {"</tool_response>", 248067},
      {"<think>", 248068}, {"</think>", 248069}, {"<|audio_start|>", 248070}, {"<|audio_end|>", 248071}, {"<tts_pad>", 248072},
      {"<tts_text_bos>", 248073}, {"<tts_text_eod>", 248074}, {"<tts_text_bos_single>", 248075}, {"<|audio_pad|>", 248076},
  };
  return m;
}

bool is_qwen4_template(std::string_view tmpl) {
  // FNV-1a over the GGUF's tokenizer.chat_template (11,373 bytes; llama.cpp's models/templates/Qwen4-35B-A3B.jinja).
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : tmpl) h = (h ^ c) * 0x100000001b3ull;
  return tmpl.size() == 11373 && h == 0xae90f9368635a80aull;
}

std::vector<ChatPart> render_qwen4(const Value& messages, const Value& tools, const Qwen4Vars& vars, bool add_generation_prompt,
                                   std::string* effort_out) {
  // ---- the variables
  V enable_thinking = vars.enable_thinking;  // `| default(none)`: Undefined and null alike are none
  if (enable_thinking && enable_thinking->is_object())
    throw ChatError("Unknown (built-in) filter 'default' for type Object");
  if (enable_thinking && !enable_thinking->is_null() && !enable_thinking->is_bool())
    throw ChatError("Jinja Exception: Unexpected enable_thinking " + jstr(enable_thinking) + ". Expected true, false or none.");
  V reasoning_effort = vars.reasoning_effort;
  if (reasoning_effort && reasoning_effort->is_object()) throw ChatError("Unknown (built-in) filter 'default' for type Object");
  if (reasoning_effort && !reasoning_effort->is_null()) {
    if (reasoning_effort->is_array()) throw ChatError("Unknown operator \"not in\" between Array and Tuple");
    if (!is_effort(reasoning_effort))
      throw ChatError("Jinja Exception: Unexpected reasoning effort " + jstr(reasoning_effort) +
                      ". Supported efforts are xhigh, high, low and off.");
  }
  const bool have_effort = reasoning_effort && !reasoning_effort->is_null();
  const bool thinking_none = !enable_thinking || enable_thinking->is_null();
  std::string effort;
  if (thinking_none) {
    effort = have_effort ? reasoning_effort->as_string() : "high";
  } else if (enable_thinking->as_bool()) {
    if (have_effort && reasoning_effort->as_string() == "off")
      throw ChatError("Jinja Exception: Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    effort = have_effort ? reasoning_effort->as_string() : "high";
  } else {
    if (have_effort && reasoning_effort->as_string() != "off")
      throw ChatError("Jinja Exception: Conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
                      reasoning_effort->as_string() + ".");
    effort = "off";
  }
  V pt = vars.preserve_thinking;  // `| default(true)`
  if (pt && pt->is_object()) throw ChatError("Unknown (built-in) filter 'default' for type Object");
  if (pt && !pt->is_null() && !pt->is_bool())
    throw ChatError("Jinja Exception: Unexpected preserve_thinking " + jstr(pt) + ". Expected true, false or none.");
  const bool preserve_thinking = !pt || pt->is_null() ? true : pt->as_bool();
  if (effort_out) *effort_out = effort;

  Out o;
  o.lit("<|im_start|>system\nReasoning effort is set to " + effort + ".");
  if (tools.truthy()) {
    o.lit("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
          "signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const auto& tool : tools.items()) {
      V fn = sub(&tool, "function");
      if (eq(sub(&tool, "type"), "function") && fn) {
        o.in(tojson(tool));
      } else if (fn) {
        Value w = Value::object();
        w.set("type", Value::string("function"));
        w.set("function", *fn);
        o.in(tojson(w));
      } else {
        Value w = Value::object();
        w.set("type", Value::string("function"));
        w.set("function", tool);
        o.in(tojson(w));
      }
      o.lit("\n");
    }
    o.lit("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    o.lit("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
  }
  o.lit("<|im_end|>\n");

  // ---- tool results in the order of their calls, when every id resolves
  struct Pending {
    long position;  // -1: none
    V message;
  };
  std::vector<V> ordered;
  std::vector<std::string> call_ids;
  std::vector<Pending> pending;
  bool unresolved = false;
  auto flush = [&]() {
    if (!unresolved) {
      // `sort(attribute='position')` is std::sort in llama.cpp's engine; the same call here gives the same order.
      std::sort(pending.begin(), pending.end(), [](const Pending& a, const Pending& b) { return a.position < b.position; });
    }
    for (const auto& p : pending) ordered.push_back(p.message);
    pending.clear();
    unresolved = false;
  };
  if (!messages.is_array()) throw ChatError("chat_template: messages must be an array");
  const auto& items = messages.items();
  for (size_t i = 0; i <= items.size(); ++i) {
    V message = i < items.size() ? &items[i] : nullptr;
    if (!message || !eq(sub(message, "role"), "tool")) {
      flush();
      if (message) {
        if (eq(sub(message, "role"), "assistant")) {
          call_ids.clear();
          V calls = sub(message, "tool_calls");
          if (calls && calls->is_array())
            for (const auto& call : calls->items()) {
              V id = sub(&call, "id");
              if (call.is_object() && id && !id->is_null()) call_ids.push_back(jstr(id));
            }
        }
        ordered.push_back(message);
      }
    } else {
      V content = sub(message, "content");
      if (content && content->is_array()) {
        for (const auto& part : content->items())
          if (!part.is_string() && (!part.is_object() || !eq(sub(&part, "type"), "text"))) unresolved = true;
      } else if (content && !content->is_null() && !content->is_string()) {
        unresolved = true;
      }
      V cid = sub(message, "tool_call_id");
      long position = -1;
      for (size_t k = 0; k < call_ids.size() && cid && !cid->is_null(); ++k)
        if (call_ids[k] == jstr(cid) && position < 0) position = long(k);
      if (position < 0) unresolved = true;
      pending.push_back({position, message});
    }
  }

  // ---- with preserve_thinking false, reasoning survives only on and after the last user turn
  long last_user = -1;
  if (!preserve_thinking)
    for (size_t i = 0; i < ordered.size(); ++i)
      if (eq(sub(ordered[i], "role"), "user")) last_user = long(i);

  for (size_t i = 0; i < ordered.size(); ++i) {
    V message = ordered[i];
    V role_v = sub(message, "role");
    const bool developer = eq(role_v, "developer");
    const std::string role = developer ? "system" : (role_v ? jstr(role_v) : std::string());
    const bool role_known = role_v && role_v->is_string();
    if (role_known && (role == "system" || role == "user")) {
      o.lit("<|im_start|>" + role + "\n");
      o.in(render_content(sub(message, "content")));
      o.lit("<|im_end|>\n");
    } else if (role_known && role == "assistant") {
      std::string reasoning;
      if (!preserve_thinking && long(i) < last_user) {
        reasoning = "";
      } else if (V rc = sub(message, "reasoning_content")) {
        // render_reasoning: a string as it is, a list of parts (llama.cpp only ever hands a string), then | trim
        reasoning = trim(rc->is_string() ? rc->as_string() : jstr(rc));
      } else if (V r = sub(message, "reasoning")) {
        reasoning = trim(r->is_string() ? r->as_string() : jstr(r));
      }
      const std::string content = trim(render_content(sub(message, "content")));
      o.lit("<|im_start|>assistant\n<think>");
      if (effort == "off" && reasoning.empty()) {
        o.lit("</think>");
      } else {
        o.in(reasoning);
        o.lit("</think>");
      }
      o.in(content);
      V calls = sub(message, "tool_calls");
      if (truthy(calls)) {
        if (!calls->is_array()) throw ChatError("chat_template: tool_calls is not a list");
        for (const auto& call : calls->items()) {
          V fn = sub(&call, "function");
          std::string name;
          V arguments;
          if (fn && fn->is_object()) {
            V n = sub(fn, "name");
            name = n ? jstr(n) : std::string();
            arguments = sub(fn, "arguments");
          } else {
            V n = sub(&call, "name");
            name = n ? jstr(n) : std::string();
            arguments = sub(&call, "arguments");
          }
          o.lit("<tool_call>\n<function=");
          o.in(name);
          o.lit(">\n");
          if (arguments && arguments->is_object()) {
            for (const auto& [k, v] : arguments->members()) {
              o.lit("<parameter=");
              o.in(k);
              o.lit(">\n");
              if (v.is_string()) o.in(v.as_string());
              else o.in(tojson(v));
              o.lit("\n</parameter>\n");
            }
          } else if (arguments && !arguments->is_null() && (!arguments->is_string() || !trim(arguments->as_string()).empty())) {
            throw ChatError("Jinja Exception: Unexpected argument types. Expected dict.");
          }
          o.lit("</function>\n</tool_call>");
        }
      }
      o.lit("<|im_end|>\n");
    } else if (role_known && role == "tool") {
      o.lit("<|im_start|>tool\n");
      o.in(render_content(sub(message, "content")));
      o.lit("\n<|im_end|>\n");
    } else {
      throw ChatError("Jinja Exception: Unexpected message role " + (role_v ? jstr(role_v) : std::string("None")) +
                      ". Supported roles are system, developer, user, assistant and tool.");
    }
  }
  if (add_generation_prompt) {
    o.lit("<|im_start|>assistant\n<think>");
    if (effort == "off") o.lit("</think>");
  }
  return std::move(o.parts);
}

// ---- llama-server's request path --------------------------------------------------------------------------------------

namespace {

constexpr const char* kMediaMarker = "<__media__>";

// A message as llama.cpp's common_chat_msg holds it after reading the request.
struct Msg {
  std::string role, content, reasoning_content, name, tool_call_id;
  std::vector<std::pair<std::string, std::string>> parts;  // (type, text or name) of a content array
  struct Call {
    std::string name, arguments, id;
  };
  std::vector<Call> calls;

  bool empty() const {
    return content.empty() && parts.empty() && calls.empty() && reasoning_content.empty() && name.empty() && tool_call_id.empty();
  }
  bool has_media() const {
    for (const auto& p : parts)
      if (p.first == "media_marker") return true;
    return false;
  }
  // render_content("\n\n"): the content, or the text parts joined.
  std::string render_content() const {
    if (!content.empty()) return content;
    std::string text;
    for (const auto& [type, t] : parts) {
      if (type != "text") continue;
      if (!text.empty()) text += "\n\n";
      text += t;
    }
    return text;
  }
};

std::string str_or(const Value& obj, std::string_view key, const std::string& def) {
  const Value* v = obj.find(key);
  return v && v->is_string() ? v->as_string() : def;
}

[[noreturn]] void fail(const std::string& what) { throw ChatError(what); }

const Value& need(const Value& obj, std::string_view key, const char* what) {
  const Value* v = obj.find(key);
  if (!v) fail(std::string("Failed to parse messages: ") + what);
  return *v;
}

std::string need_string(const Value& obj, std::string_view key, const char* what) {
  const Value& v = need(obj, key, what);
  if (!v.is_string()) fail(std::string("Failed to parse messages: ") + what + " is not a string");
  return v.as_string();
}

Msg read_message(const Value& message, bool allow_image) {
  if (!message.is_object()) fail("All non-assistant messages must contain 'content'");
  Msg m;
  const std::string role0 = str_or(message, "role", "");
  const Value* content = message.find("content");
  if (role0 != "assistant" && !content) fail("All non-assistant messages must contain 'content'");
  if (role0 == "assistant" && !content && !message.find("tool_calls"))
    fail("Assistant message must contain either 'content' or 'tool_calls'!");
  // oaicompat_content_load_media: only for an array content
  if (content && content->is_array()) {
    for (const auto& part : content->items()) {
      const std::string type = str_or(part, "type", "");
      const char* hint = " input is not supported - hint: if this is unexpected, you may need to provide the mmproj";
      if (type == "image_url") {
        if (!allow_image) fail(std::string("image") + hint);
      } else if (type == "input_audio") {
        fail(std::string("audio") + hint);
      } else if (type == "input_video" || type == "video_url") {
        fail(std::string("video") + hint);
      } else if (type != "text" && type != "tool_reference") {
        fail("unsupported content[].type");
      }
    }
  } else if (content && !content->is_string() && !content->is_null()) {
    fail("Expected 'content' to be a string or an array");
  }
  m.role = need_string(message, "role", "Missing 'role'");
  if (content) {
    if (content->is_string()) {
      m.content = content->as_string();
    } else if (content->is_array()) {
      for (const auto& part : content->items()) {
        const std::string type = str_or(part, "type", "");
        if (type == "image_url") {
          m.parts.emplace_back("media_marker", kMediaMarker);
        } else if (type == "text") {
          m.parts.emplace_back(type, need_string(part, "text", "content part text"));
        } else {
          m.parts.emplace_back(type, need_string(part, "name", "content part name"));
        }
      }
    }
  }
  if (const Value* calls = message.find("tool_calls"); calls && !calls->is_null()) {
    if (!calls->is_array()) fail("Failed to parse messages: tool_calls is not an array");
    for (const auto& tc : calls->items()) {
      const Value* type = tc.find("type");
      if (!type) fail("Failed to parse messages: Missing tool call type");
      if (!eq(type, "function")) fail("Failed to parse messages: Unsupported tool call type");
      const Value* fc = tc.find("function");
      if (!fc) fail("Failed to parse messages: Missing tool call function");
      if (!fc->find("name")) fail("Failed to parse messages: Missing tool call name");
      Msg::Call c;
      c.name = need_string(*fc, "name", "tool call name");
      const Value& args = need(*fc, "arguments", "tool call arguments");
      c.arguments = args.is_string() ? args.as_string() : jinja_tojson(args, false);
      if (const Value* id = tc.find("id")) {
        if (!id->is_string()) fail("Failed to parse messages: tool call id is not a string");
        c.id = id->as_string();
      }
      m.calls.push_back(std::move(c));
    }
  } else if (calls == nullptr && !content) {
    fail("Failed to parse messages: Expected 'content' or 'tool_calls'");
  }
  if (message.find("reasoning_content")) m.reasoning_content = need_string(message, "reasoning_content", "reasoning_content");
  if (message.find("name")) m.name = need_string(message, "name", "name");
  if (message.find("tool_call_id")) m.tool_call_id = need_string(message, "tool_call_id", "tool_call_id");
  return m;
}

// to_json_oaicompat, then the workarounds the template needs (role "developer" is system, tool-call arguments are objects).
Value message_json(const Msg& m) {
  Value j = Value::object();
  j.set("role", Value::string(m.role == "developer" ? "system" : m.role));
  if (!m.content.empty()) {
    j.set("content", Value::string(m.content));
  } else if (!m.parts.empty()) {
    if (m.has_media()) {
      // join the parts with newlines, none before or after a media marker
      std::string text;
      bool last_was_marker = false;
      for (const auto& [type, t] : m.parts) {
        bool newline = true;
        if (type == "text") {
          newline = !last_was_marker && !text.empty();
          last_was_marker = false;
        } else if (type == "media_marker") {
          newline = false;
          last_was_marker = true;
        } else {
          continue;
        }
        if (newline) text += '\n';
        text += t;
      }
      j.set("content", Value::string(text));
    } else {
      std::vector<Value> parts;
      for (const auto& [type, text] : m.parts) {
        Value p = Value::object();
        p.set("type", Value::string(type));
        p.set(type == "tool_reference" ? "name" : "text", Value::string(text));
        parts.push_back(std::move(p));
      }
      j.set("content", Value::array(std::move(parts)));
    }
  } else {
    j.set("content", Value::string(""));
  }
  if (!m.reasoning_content.empty()) j.set("reasoning_content", Value::string(m.reasoning_content));
  if (!m.name.empty()) j.set("name", Value::string(m.name));
  if (!m.tool_call_id.empty()) j.set("tool_call_id", Value::string(m.tool_call_id));
  if (!m.calls.empty()) {
    std::vector<Value> calls;
    for (const auto& c : m.calls) {
      Value fn = Value::object();
      fn.set("name", Value::string(c.name));
      try {
        fn.set("arguments", parse_llama_json(c.arguments));
      } catch (const ChatError& e) {
        fail(std::string("Failed to parse tool call arguments as JSON: ") + e.what());
      }
      Value tc = Value::object();
      tc.set("type", Value::string("function"));
      tc.set("function", std::move(fn));
      if (!c.id.empty()) tc.set("id", Value::string(c.id));
      calls.push_back(std::move(tc));
    }
    j.set("tool_calls", Value::array(std::move(calls)));
  }
  return j;
}

// The request as nlohmann reads it, which keeps an integer above INT64_MAX (up to UINT64_MAX) as it is where llama_json wraps it as the
// template's engine does (get<int64_t>): the tool schemas the grammar is built from are read this way.
Value nlohmann_json(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::Int: {
      const std::string& d = v.int_digits();
      errno = 0;
      if (d[0] == '-') {
        std::strtoll(d.c_str(), nullptr, 10);
        return errno == 0 ? v : Value::number(std::strtod(d.c_str(), nullptr));
      }
      std::strtoull(d.c_str(), nullptr, 10);
      return errno == 0 ? v : Value::number(std::strtod(d.c_str(), nullptr));
    }
    case Value::Kind::Array: {
      std::vector<Value> items;
      for (const auto& x : v.items()) items.push_back(nlohmann_json(x));
      return Value::array(std::move(items));
    }
    case Value::Kind::Object: {
      Value o = Value::object();
      for (const auto& [k, x] : v.members()) o.set(k, nlohmann_json(x));
      return o;
    }
    default: return v;
  }
}

// A container nested 128 levels deep or more is refused as the engine's from_json does (the messages array is level 0).
void check_depth(const Value& v, int depth) {
  if (v.is_array()) {
    if (depth >= 128) fail("JSON is nested more than 128 levels deep");
    for (const auto& x : v.items()) check_depth(x, depth + 1);
  } else if (v.is_object()) {
    if (depth >= 128) fail("JSON is nested more than 128 levels deep");
    for (const auto& [k, x] : v.members()) check_depth(x, depth + 1);
  }
}

}  // namespace

Qwen4Chat render_qwen4_request(const Value& raw, bool allow_image) {
  const Value body = llama_json(raw);
  const Value nbody = nlohmann_json(raw);
  if (!body.is_object()) fail("'messages' is required");
  Qwen4Chat chat;
  Qwen4Mode& mode = chat.mode;

  // tools, stream, tool_choice as the server reads them
  const Value* tools_v = body.find("tools");
  const bool has_tools = tools_v && tools_v->is_array() && !tools_v->items().empty();
  const Value* tc_v = body.find("tool_choice");
  const Value tool_choice_v = tc_v && !tc_v->is_null() ? *tc_v : Value::string("auto");

  auto json_or = [](const Value& obj, std::string_view key, Value def) {
    const Value* v = obj.find(key);
    return v && !v->is_null() ? *v : def;
  };
  // json_schema, grammar and response_format as oaicompat_chat_params_parse reads them (the body as nlohmann reads it for the schema)
  auto read_schema = [&](const Value& b) {
    const Value* js = b.find("json_schema");
    Value json_schema = js ? *js : Value::null();
    std::string grammar = str_or(b, "grammar", "");
    if (!json_schema.is_null() && !grammar.empty()) fail("Cannot use both json_schema and grammar");
    if (b.find("response_format")) {
      const Value rf = json_or(b, "response_format", Value::object());
      const std::string type = str_or(rf, "type", "");
      if (type == "json_object") {
        const bool json_schema_empty = json_schema.is_null() || (json_schema.is_object() && json_schema.members().empty()) ||
                                       (json_schema.is_array() && json_schema.items().empty());
        if (rf.find("schema") || json_schema_empty) json_schema = json_or(rf, "schema", Value::object());
      } else if (type == "json_schema") {
        if (rf.find("json_schema")) json_schema = json_or(json_or(rf, "json_schema", Value::object()), "schema", Value::object());
        else json_schema = json_or(rf, "schema", Value::object());
      } else if (!type.empty() && type != "text") {
        fail("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + type);
      }
    }
    if (json_schema.is_object() && json_schema.members().empty()) json_schema.set("type", Value::string("object"));
    return json_schema;
  };
  const Value json_schema = read_schema(body);
  const Value mode_schema = read_schema(nbody);

  const Value* messages_v = body.find("messages");
  if (!messages_v) fail("'messages' is required");
  if (!messages_v->is_array()) fail("Expected 'messages' to be an array");
  std::vector<Msg> msgs;
  for (const auto& m : messages_v->items()) msgs.push_back(read_message(m, allow_image));

  // tools as common_chat_tools_parse_oaicompat reads them, and the template's tools array
  Value tools_json = Value::null();
  if (tools_v && !tools_v->is_null()) {
    if (!tools_v->is_array()) fail("Failed to parse tools: Expected 'tools' to be an array");
    std::vector<Value> out;
    size_t tool_i = 0;
    for (const auto& tool : tools_v->items()) {
      const Value* ntool = nbody.find("tools")->items().size() > tool_i ? &nbody.find("tools")->items()[tool_i] : &tool;
      ++tool_i;
      if (!tool.find("type")) fail("Failed to parse tools: Missing tool type");
      if (!eq(tool.find("type"), "function")) fail("Failed to parse tools: Unsupported tool type");
      const Value* fn = tool.find("function");
      if (!fn) fail("Failed to parse tools: Missing tool function");
      const Value* name = fn->find("name");
      if (!name || !name->is_string()) fail("Failed to parse tools: the function's name is missing or not a string");
      const Value* desc = fn->find("description");
      if (desc && !desc->is_string()) fail("Failed to parse tools: the function's description is not a string");
      const Value* defer = fn->find("defer_loading") ? fn->find("defer_loading") : tool.find("defer_loading");
      if (defer && !defer->is_bool()) fail("Failed to parse tools: Expected 'defer_loading' to be a boolean");
      const Value* params = fn->find("parameters");
      Value f = Value::object();
      f.set("name", *name);
      f.set("description", desc && desc->is_string() ? *desc : Value::string(""));
      f.set("parameters", params ? *params : Value::object());
      if (defer && defer->as_bool()) f.set("defer_loading", Value::boolean(true));
      Value t = Value::object();
      t.set("type", Value::string("function"));
      t.set("function", std::move(f));
      out.push_back(std::move(t));
      Qwen4Tool qt;
      qt.name = name->as_string();
      // common_chat_tool_parameters: an absent, null or empty schema is an object with no properties
      const Value* nfn = ntool->find("function");
      const Value* nparams = nfn ? nfn->find("parameters") : nullptr;
      Value p = nparams ? *nparams : Value::object();
      if (p.is_null() || (p.is_object() && p.members().empty())) {
        p = Value::object();
        p.set("type", Value::string("object"));
        p.set("properties", Value::object());
      }
      qt.parameters = std::move(p);
      mode.tools.push_back(std::move(qt));
    }
    if (!out.empty()) tools_json = Value::array(std::move(out));
  }

  // tool_choice (common_chat_tool_choice_parse_oaicompat)
  if (eq(&tool_choice_v, "auto")) {
    mode.tool_choice = Qwen4ToolChoice::Auto;
  } else if (eq(&tool_choice_v, "none")) {
    mode.tool_choice = Qwen4ToolChoice::None;
  } else if (eq(&tool_choice_v, "required")) {
    mode.tool_choice = Qwen4ToolChoice::Required;
  } else {
    const Value* type = tool_choice_v.is_object() ? tool_choice_v.find("type") : nullptr;
    auto name_of = [&](const Value& v) -> std::string {
      const Value* f = v.is_object() ? v.find("function") : nullptr;
      const Value* n = f && f->is_object() ? f->find("name") : nullptr;
      if (!n || !n->is_string()) fail("Invalid tool_choice: " + json::dump(tool_choice_v));
      return n->as_string();
    };
    if (eq(type, "function")) {
      mode.tool_choice = Qwen4ToolChoice::Required;
      mode.allowed.push_back(name_of(tool_choice_v));
    } else if (eq(type, "allowed_tools")) {
      const Value* allowed = tool_choice_v.find("allowed_tools");
      const Value* m = allowed && allowed->is_object() ? allowed->find("mode") : nullptr;
      const Value* list = allowed && allowed->is_object() ? allowed->find("tools") : nullptr;
      if (!m || !list) fail("Invalid tool_choice: " + json::dump(tool_choice_v));
      if ((!eq(m, "auto") && !eq(m, "required")) || !list->is_array())
        fail("allowed_tools requires mode auto or required and a tools array");
      mode.tool_choice = eq(m, "required") ? Qwen4ToolChoice::Required : Qwen4ToolChoice::Auto;
      for (const auto& t : list->items()) {
        if (!eq(t.is_object() ? t.find("type") : nullptr, "function")) fail("allowed_tools entries must have type function");
        mode.allowed.push_back(name_of(t));
      }
      if (mode.allowed.empty()) {
        if (mode.tool_choice == Qwen4ToolChoice::Required) fail("Required allowed_tools must contain at least one function");
        mode.tool_choice = Qwen4ToolChoice::None;
      }
    } else {
      fail("Invalid tool_choice: " + json::dump(tool_choice_v));
    }
    for (const auto& n : mode.allowed) {
      const auto count = std::count_if(mode.tools.begin(), mode.tools.end(), [&](const Qwen4Tool& t) { return t.name == n; });
      if (n.empty() || count != 1) fail("tool_choice function name must match exactly one supplied tool: " + n);
    }
  }

  const Value* par = body.find("parallel_tool_calls");
  mode.parallel_tool_calls = par && par->is_bool() ? par->as_bool() : true;

  const Value* agp = body.find("add_generation_prompt");
  bool add_generation_prompt = agp && agp->is_bool() ? agp->as_bool() : true;
  enum class Cont { None, Auto, Content, Reasoning } cont = Cont::None;
  if (const Value* c = body.find("continue_final_message")) {
    if (c->is_null()) cont = Cont::None;
    else if (c->is_bool()) cont = c->as_bool() ? Cont::Auto : Cont::None;
    else if (eq(c, "reasoning_content")) cont = Cont::Reasoning;
    else if (eq(c, "content")) cont = Cont::Content;
    else fail("Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\"");
  }
  if (cont == Cont::None && !msgs.empty() && msgs.back().role == "assistant") {
    if (msgs.size() >= 2 && msgs[msgs.size() - 2].role == "assistant")
      fail("Cannot have 2 or more assistant messages at the end of the list.");
    cont = Cont::Auto;
    add_generation_prompt = false;
  }
  if (cont != Cont::None && add_generation_prompt) fail("Cannot set both add_generation_prompt and continue_final_message to true.");
  if (cont != Cont::None && !msgs.empty() && msgs.back().role == "assistant" && !msgs.back().calls.empty())
    fail("Cannot continue an assistant message that contains tool calls.");

  if (const Value* rfmt = body.find("reasoning_format")) {
    if (!rfmt->is_string()) fail("reasoning_format is not a string");
    const std::string& n = rfmt->as_string();
    if (n != "none" && n != "auto" && n != "deepseek" && n != "deepseek-legacy") fail("Unknown reasoning format: " + n);
    mode.extract_reasoning = n != "none";
  }
  if (!tools_json.is_null() && mode.tool_choice != Qwen4ToolChoice::None) {
    if (body.find("grammar")) fail("Cannot use custom grammar constraints with tools.");
    if (!json_schema.is_null()) fail("Cannot use response_format or json_schema with tools.");
  }
  (void)has_tools;
  mode.response_schema = mode_schema.is_object() ? mode_schema : Value::null();

  // chat_template_kwargs: merged as dumped JSON; enable_thinking true/false sets the default, a string is refused
  std::vector<std::pair<std::string, Value>> kwargs;
  if (const Value* kw = body.find("chat_template_kwargs"); kw && kw->is_object())
    for (const auto& [k, v] : kw->members()) kwargs.emplace_back(k, v);
  auto kwarg = [&](std::string_view k) -> const Value* {
    for (const auto& [name, v] : kwargs)
      if (name == k) return &v;
    return nullptr;
  };
  auto erase_kwarg = [&](std::string_view k) {
    kwargs.erase(std::remove_if(kwargs.begin(), kwargs.end(), [&](const auto& p) { return p.first == k; }), kwargs.end());
  };
  bool enable_thinking = true;  // the server's default
  if (const Value* e = kwarg("enable_thinking")) {
    if (e->is_bool()) enable_thinking = e->as_bool();
    else if (e->is_string()) fail("invalid type for \"enable_thinking\" (expected boolean, got string)");
  }
  // reasoning_effort: levels llama.cpp finds for this template are low, high and xhigh; minimal, medium and max it refuses
  if (body.find("reasoning_effort")) {
    const std::string re = str_or(body, "reasoning_effort", "");
    if (re == "none" || re == "off") {
      enable_thinking = false;
      erase_kwarg("reasoning_effort");
    } else if (!re.empty()) {
      if (re == "minimal" || re == "medium" || re == "max")
        fail("reasoning_effort \"" + re + "\" is not supported by the chat template, supported levels: low, high, xhigh");
      erase_kwarg("reasoning_effort");
      kwargs.emplace_back("reasoning_effort", Value::string(re));
    }
  }

  // the template's variables: the server's enable_thinking, then every kwarg over it
  const Value et_default = Value::boolean(enable_thinking);
  Qwen4Vars vars;
  vars.enable_thinking = kwarg("enable_thinking") ? kwarg("enable_thinking") : &et_default;
  vars.reasoning_effort = kwarg("reasoning_effort");
  vars.preserve_thinking = kwarg("preserve_thinking");
  Value preserve_reasoning_alias;
  if (const Value* pr = kwarg("preserve_reasoning"); pr && pr->is_bool() && !vars.preserve_thinking) {
    preserve_reasoning_alias = *pr;
    vars.preserve_thinking = &preserve_reasoning_alias;
  }

  chat.continuation = cont != Cont::None;
  // The final message of a continuation is not rendered by the template; it is appended to the prompt.
  std::optional<Msg> last;
  if (cont != Cont::None && !msgs.empty()) {
    last = std::move(msgs.back());
    msgs.pop_back();
    if (cont == Cont::Auto)
      cont = !last->reasoning_content.empty() && last->content.empty() && last->parts.empty() ? Cont::Reasoning : Cont::Content;
  }
  std::vector<Value> mj;
  for (const auto& m : msgs) mj.push_back(message_json(m));
  const Value messages_json = Value::array(std::move(mj));
  check_depth(messages_json, 0);
  if (!tools_json.is_null()) check_depth(tools_json, 0);
  std::string effort;
  chat.parts = render_qwen4(messages_json, tools_json, vars, add_generation_prompt && cont == Cont::None, &effort);
  const bool off = effort == "off";

  // The conversation before the final message (no generation prompt), for a snapshot there: only when nothing is continued (so the
  // final message is not an assistant's). The caller checks it is a prefix of the prompt.
  if (cont == Cont::None && msgs.size() >= 2) {
    std::vector<Value> head(messages_json.items().begin(), messages_json.items().end() - 1);
    try {
      chat.prefix_parts = render_qwen4(Value::array(std::move(head)), tools_json, vars, false);
      chat.has_prefix = true;
    } catch (const ChatError&) {
    }
  }

  // The generation prompt: what the template adds for the model's turn (without a continuation it is in the prompt).
  chat.generation_prompt = std::string("<|im_start|>assistant\n<think>") + (off ? "</think>" : "");
  chat.generation_parts = {{chat.generation_prompt, false}};
  if (last && !last->empty()) {
    Out g;
    g.lit("<|im_start|>assistant\n<think>");
    g.in(last->reasoning_content);
    if (cont == Cont::Content) {
      g.lit("</think>");
      g.in(last->render_content());
    }
    chat.generation_parts = g.parts;
    chat.generation_prompt.clear();
    for (const auto& p : g.parts) {
      chat.generation_prompt += p.text;
      if (!chat.parts.empty() && chat.parts.back().input == p.input) chat.parts.back().text += p.text;
      else chat.parts.push_back(p);
    }
    chat.continued = true;
  }

  // llama-server builds the output parser with the prompt; a tool schema or response format outside its supported subset is refused here
  {
    const peg::Arena arena = build_qwen4_arena(qwen4_default_specials(), mode);
    chat.grammar = qwen4_grammar(arena, mode);
  }

  if (allow_image) {
    // mtmd: each media marker becomes <|vision_start|>, the image's pad tokens and <|vision_end|>
    const std::string repl = std::string("<|vision_start|>") + kQwen4ImagePad + "<|vision_end|>";
    auto expand = [&](const std::vector<ChatPart>& in) {
    std::vector<ChatPart> out;
    for (const auto& p : in) {
      size_t at = 0;
      for (size_t f; (f = p.text.find(kMediaMarker, at)) != std::string::npos;) {
        if (f > at) out.push_back({p.text.substr(at, f - at), p.input});
        out.push_back({repl, false});
        at = f + std::string(kMediaMarker).size();
      }
      if (at < p.text.size()) out.push_back({p.text.substr(at), p.input});
    }
    return out;
    };
    chat.parts = expand(chat.parts);
    if (chat.has_prefix) chat.prefix_parts = expand(chat.prefix_parts);
  }
  return chat;
}

}  // namespace eklow::text
