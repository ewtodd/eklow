// Qwen 4 35B-A3B's chat template, ported from the chat_template.jinja that unsloth's and llama.cpp's GGUF carries (the same file
// as llama.cpp 59b71652's models/templates/Qwen4-35B-A3B.jinja, sha256 50383841...; it differs from Hugging Face's
// tokenizer-compat/chat_template.jinja in the assistant turn: `<think>` + reasoning + `</think>` + content always, where
// Hugging Face's writes `<think></think>` for a turn without reasoning at effort off), and the request handling around it
// that llama-server 59b71652's --jinja path does, which is what eklow follows (Q0's ground truth). The port renders what
// llama.cpp's Jinja engine renders and splits the output into parts so that text from the request is tokenized without special
// tokens: a user who writes "<|im_end|>" gets those characters, not a turn boundary (llama.cpp parses special tokens
// everywhere, so its ids differ from eklow's on such a request, on purpose).
//
// The template writes, in order:
//   - a system block `Reasoning effort is set to EFFORT.` (xhigh, high (the default), low or off) with the tools, if any, as
//     `# Tools` ... `<tools>` one tojson line each `</tools>` and the call format;
//   - each message as `<|im_start|>ROLE\nTEXT<|im_end|>\n`; an assistant's as `<think>REASONING</think>CONTENT` then each call
//     `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`; a tool result as
//     role `tool`; runs of tool results are put in the order of the calls they answer when every id resolves;
//   - the generation prompt `<|im_start|>assistant\n<think>`, with `</think>` at effort off.
// Efforts: reasoning_effort (the OpenAI field or a chat_template_kwarg) low, high, xhigh, off; none turns thinking off;
// minimal, medium and max are refused by llama-server; enable_thinking false means off; preserve_thinking false drops
// the reasoning of assistant turns before the last user message.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "core/json_value.hpp"
#include "text/chat.hpp"
#include "text/qwen4_mode.hpp"
#include <unordered_map>

namespace eklow::text {

// The template's variables as llama.cpp hands them (nullptr: not defined, as opposed to JSON null, which is `none`).
struct Qwen4Vars {
  const json::Value* enable_thinking = nullptr;
  const json::Value* reasoning_effort = nullptr;
  const json::Value* preserve_thinking = nullptr;
};

// The template over `messages` as llama.cpp hands them (role, content as a string or a list of {type, text} parts,
// reasoning_content, tool_call_id, tool_calls with `arguments` already parsed) and `tools` as OpenAI's
// {type, function: {name, description, parameters}} (null or empty: none). Throws ChatError where the template raises (the
// message is the template's) or where llama.cpp's engine fails on the input.
std::vector<ChatPart> render_qwen4(const json::Value& messages, const json::Value& tools, const Qwen4Vars& vars,
                                   bool add_generation_prompt, std::string* effort_out = nullptr);

struct Qwen4Chat {
  std::vector<ChatPart> parts;  // the prompt, with the generation prompt (or the continued message) at the end
  // The text the model's turn starts with and the output parser reads first: `<|im_start|>assistant\n<think>`, with `</think>`
  // at effort off, or the continued message's `<|im_start|>assistant\n<think>REASONING[</think>CONTENT]`. Empty when ... never.
  std::string generation_prompt;
  std::vector<ChatPart> generation_parts;  // generation_prompt, as the pieces the prompt's end was made of
  bool continued = false;                  // the prompt ends with the final message, continued
  bool continuation = false;               // the request asked to continue its final message (the output parser reads the prompt's tail first)
  // The conversation before the final message, rendered alike without the generation prompt (media markers expanded alike); has_prefix
  // is false for a continuation, a single message, or a render that failed.
  std::vector<ChatPart> prefix_parts;
  bool has_prefix = false;
  Qwen4Mode mode;                          // for the output parser and the grammar
  // The grammar llama-server builds for the request (GBNF text, token ids as <[N]>): empty with no tools (or tool_choice none) and no
  // response format. text/grammar_text_qwen4.hpp; the sampler's side is serve/tool_grammar_qwen4.hpp.
  std::string grammar;
  bool grammar_lazy = false;                // always false for this parser: the grammar scans for the call itself
};

// With allow_image (a server with Qwen 4's vision tower), an image_url part is a media part as llama-server makes it: its text is
// the media marker, joined to its neighbours with newlines, and mtmd replaces it with `<|vision_start|>`, the image's pad
// tokens and `<|vision_end|>`: the prompt here holds `<|vision_start|><|image_pad|><|vision_end|>` for each, the pad being the
// placeholder for the caller to expand to the image's rows in the order of the parts. Without, an image part is refused as
// llama-server refuses it without an mmproj; audio and video always are.
inline constexpr const char* kQwen4ImagePad = "<|image_pad|>";
Qwen4Chat render_qwen4_request(const json::Value& body, bool allow_image = false);

// Qwen 4's control and user-defined tokens by text (the GGUF's ids), which the parser and the grammar name.
const std::unordered_map<std::string, int32_t>& qwen4_default_specials();

// Whether `tmpl` is the template that was ported (byte for byte): the caller refuses a GGUF that carries anything else.
bool is_qwen4_template(std::string_view tmpl);

}  // namespace eklow::text
