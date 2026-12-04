// JSON as llama.cpp reads and writes it: nlohmann's numbers and refusals on a request body, and Jinja's tojson (Qwen 4's
// chat template and tool-call arguments use them).
#pragma once

#include <string>
#include <string_view>

#include "core/json_value.hpp"
#include "text/chat.hpp"

namespace eklow::text {

// The number a JSON number becomes in llama.cpp (nlohmann json, int64 reads): an integer above INT64_MAX but within UINT64
// wraps around to a negative one, a larger integer is a double, and an infinite double is null. Applied to every request
// before use; exposed for tests.
json::Value llama_json(const json::Value& v);

// json::parse as llama.cpp's reader (nlohmann) takes text: it refuses what eklow's parser repairs (half a surrogate pair
// in a \u escape) or rounds (a float that overflows), and its numbers are llama_json's. Throws ChatError. A request body
// should be read with it too.
json::Value parse_llama_json(std::string_view text);
// The same checks, but the numbers as nlohmann stores them (an integer above INT64_MAX stays as it is): for requests that use
// nlohmann's own view as well as the engine's (Qwen 4's tool schemas, llama_json applied by the reader).
json::Value parse_llama_json_raw(std::string_view text);

// `json.dumps(v, ensure_ascii=False, sort_keys=sort_keys, separators=(",", ":"))`, with llama.cpp's escapes: what
// the template's tojson writes.
std::string jinja_tojson(const json::Value& v, bool sort_keys);

}  // namespace eklow::text
