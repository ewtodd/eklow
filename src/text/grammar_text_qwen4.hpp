// The text of the grammar llama.cpp 59b71652 builds from a Qwen 4 request's parser: the PEG's rules as GBNF (common/peg-parser.cpp
// build_grammar), a tool parameter's schema as GBNF (common/json-schema-to-grammar.cpp), the Aho-Corasick complement of the
// delimiters, the trigger scan. Equal to llama-server's byte for byte (tools/ref/qwen4/grammar_text_compare.py), which is what
// lets the grammar engine (serve/tool_grammar_qwen4.*) stand in for its sampler.
#pragma once

#include <string>

#include "text/peg.hpp"
#include "text/qwen4_mode.hpp"

namespace eklow::text {

// The grammar of the arena as llama.cpp builds it: with lazy (tool_choice auto, no response format) the scan for a tool call's
// start; otherwise the whole parser from its root.
std::string build_grammar_text(const peg::Arena& arena, bool lazy);

// The grammar a request carries (llama.cpp's common_chat_params::grammar): empty without tools, or with tool_choice none and no
// response format.
std::string qwen4_grammar(const peg::Arena& arena, const Qwen4Mode& mode);

}  // namespace eklow::text
