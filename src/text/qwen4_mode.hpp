// What the output parser and the tool grammar need of a Qwen 4 request, as llama.cpp 59b71652's qwen3-coder parser
// (common/parsers/qwen3-coder.cpp) builds itself from the request.
#pragma once

#include <string>
#include <vector>

#include "core/json_value.hpp"

namespace eklow::text {

enum class Qwen4ToolChoice { Auto, None, Required };

struct Qwen4Tool {
  std::string name;
  json::Value parameters;  // the declared JSON schema (an object; the request's, or {})
};

struct Qwen4Mode {
  std::vector<Qwen4Tool> tools;         // the request's tools in order (all of them, whatever tool_choice allows)
  std::vector<std::string> allowed;     // tool_choice names a function or lists allowed ones: only these are read (empty: all)
  Qwen4ToolChoice tool_choice = Qwen4ToolChoice::Auto;
  bool parallel_tool_calls = true;      // more than one call in a turn (llama.cpp's default for this template)
  json::Value response_schema;          // a JSON schema constrains the answer (an object), or null
  bool extract_reasoning = true;        // reasoning_format is not "none"

  bool has_response_format() const { return response_schema.is_object() && !response_schema.members().empty(); }
  // Tool calls are read: tools were given and tool_choice is not "none" (and no response format: then it is an error).
  bool use_tools() const { return !tools.empty() && tool_choice != Qwen4ToolChoice::None; }
  // The tools the parser and the grammar know: all, or the allowed ones, in the request's order.
  std::vector<const Qwen4Tool*> active_tools() const {
    std::vector<const Qwen4Tool*> out;
    for (const auto& t : tools) {
      bool ok = allowed.empty();
      for (const auto& a : allowed) ok |= a == t.name;
      if (ok) out.push_back(&t);
    }
    return out;
  }
};

}  // namespace eklow::text
