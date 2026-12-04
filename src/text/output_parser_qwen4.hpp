// Qwen 4 35B-A3B's generated output, parsed as it streams, as llama.cpp 59b71652's qwen3-coder parser reads it
// (common/parsers/qwen3-coder.cpp, run through llama-server's session: the PEG parse of the whole output after each token,
// the message mapper, the diff between messages). The turn is
//   <|im_start|>assistant\n<think> REASONING </think> CONTENT [<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
//   ... </function>\n</tool_call> ...]
// where the generation prompt (the prompt's last tokens, `<|im_start|>assistant\n<think>` or a continued message) is read
// first; reasoning ends at `</think>` or at `<tool_call>` (both tokens, not text), a call is read only when tools were
// given and tool_choice is not "none". What the message holds is whatever the PEG decides, which is why this ports the PEG
// (text/peg.hpp) and not its effect: string parameters are the raw text, the others are read as JSON (with Python spellings
// and single quotes fixed), required parameters may come in any order, a call never closed keeps what it had.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "text/chat.hpp"
#include "text/output.hpp"
#include "text/peg.hpp"
#include "text/qwen4_mode.hpp"
#include "text/tokenizer_qwen.hpp"

namespace eklow::text {

// The parser llama.cpp builds for a request, as an arena. `specials`: the vocabulary's control and user-defined tokens by
// text (a token not named is matched as text). Throws ChatError where llama.cpp's builder throws (a tool schema outside its
// supported subset, a response format schema the same).
peg::Arena build_qwen4_arena(const std::unordered_map<std::string, int32_t>& specials, const Qwen4Mode& mode);
std::unordered_map<std::string, int32_t> qwen4_specials(const QwenTokenizer& tok);

// llama.cpp's common_chat_msg, the parts the server reads.
struct Qwen4Message {
  struct Call {
    std::string name, arguments, id;
    bool operator==(const Call& o) const { return name == o.name && arguments == o.arguments && id == o.id; }
  };
  std::string reasoning, content;
  std::vector<Call> calls;
  bool empty() const { return content.empty() && calls.empty() && reasoning.empty(); }
  bool operator==(const Qwen4Message& o) const { return reasoning == o.reasoning && content == o.content && calls == o.calls; }
};

// One element of llama.cpp's per-token message diff (common_chat_msg_diff): text appended to the reasoning or the content, or the
// change of the last call (its name and the arguments appended) or a call that began.
struct Qwen4Diff {
  std::string reasoning, content;
  long tool_call_index = -1;
  std::string name, arguments, id;
};

class Qwen4OutputParser {
 public:
  // `generation_ids`: the tokens of Qwen4Chat::generation_prompt as the prompt tokenizes them. `continued`: the request
  // continued its final message (the prompt's tail is then in the message already).
  Qwen4OutputParser(const QwenTokenizer& tok, const Qwen4Mode& mode, std::span<const int32_t> generation_ids, bool continued);

  // One generated token; the delta is the new text and the calls that finished with it.
  OutputDelta push(int32_t id);
  // The output ended (the token limit, a stop): the last parse is complete; the calls still open are delivered, cut off.
  OutputDelta finish();
  // The last token of the output together with the end: llama.cpp parses it only once, as a complete input.
  OutputDelta finish_with(int32_t id);

  bool is_end(int32_t id) const { return id == im_end_ || id == endoftext_; }

  // Everything parsed so far, the continued message included.
  const Qwen4Message& message() const { return result_; }
  // llama.cpp's exceptions (the output does not match, a diff that cannot be made, nesting too deep) as they would have been
  // raised; after the first one the message stays as it was before it and further tokens are ignored.
  const std::vector<std::string>& errors() const { return errors_; }
  // llama.cpp's diff of the last token (for the checks): what its server would have streamed.
  const std::vector<Qwen4Diff>& last_diffs() const { return diffs_; }
  // The turn's tokens fed so far (without the generation prompt).
  bool failed() const { return failed_; }

  // Used by finish() and the tools: the number of tool calls whose end the parse has seen.
  size_t closed_calls() const { return closed_; }

 private:
  Qwen4Message parse(bool partial, size_t* closed);
  OutputDelta advance(bool last);
  bool diff_throws(const Qwen4Message& prv, const Qwen4Message& now) const;

  const QwenTokenizer& tok_;
  Qwen4Mode mode_;
  peg::Arena arena_;
  int32_t im_end_, endoftext_;
  std::string input_;
  std::vector<int32_t> tokens_;
  Qwen4Message result_;
  size_t delivered_calls_ = 0, closed_ = 0;
  Qwen4Message sent_;  // the message of the last token (llama.cpp's diff is made against it)
  std::string delivered_reasoning_, delivered_content_;  // what the deltas have carried
  std::vector<std::string> errors_;
  std::vector<Qwen4Diff> diffs_;
  bool failed_ = false, finished_ = false;
};

}  // namespace eklow::text
