// Constrained decoding of Qwen 4's tool calls (and response formats), token by token, with the semantics of llama.cpp 59b71652's
// grammar sampler (src/llama-grammar.cpp) on the grammar its Qwen 4 parser builds (text/grammar_text_qwen4.hpp, equal to llama-server's
// byte for byte). The grammar is not lazy: it holds from the first generated token, after the generation prompt's tokens (the
// server feeds them to the sampler first, as llama.cpp's common_sampler does). DECISIONS 2026-12-03, "the Qwen 4 text layer".
//
// This is llama.cpp's engine over the grammar text, not a hand-written automaton: the GBNF is parsed as llama.cpp parses it
// (repetitions expanded into rules, character classes, `<[id]>` and `!<[...]>` token elements), stacks advance as its
// llama_grammar_advance_stack does, a token is judged as it judges it: a token a rule names (the `<[...]>` ids) matches only a
// rule that names it by id; any other token by its text, code point by code point, with a trailing partial UTF-8 character carried to
// the next token. Tokens llama.cpp can never accept (an empty text, one that starts with NUL, one that cannot continue a pending
// character) are never allowed. A set of stacks is interned and the transition on a code point memoized, so the allowed set of a
// state costs one pass over the vocabulary the first time and a lookup after, shared by every request with the same grammar.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "text/tokenizer_qwen.hpp"

namespace eklow::serve {

// Tests and A/B timing: the first pass over the vocabulary as it was before 2026-12-04 (every token stepped), for allowed() sets not yet cached.
extern bool g_grammar_old_pass;

// What the grammar needs from the vocabulary, built once per tokenizer and shared by every request.
struct Qwen4GrammarVocab {
  // `eog`: the ids the vocabulary says end a generation (llama.cpp's is_eog): Qwen 4's are 248044, 248046, 248063, 248064, 248065.
  explicit Qwen4GrammarVocab(const text::QwenTokenizer& tok, std::vector<int32_t> eog = {248044, 248046, 248063, 248064, 248065});

  struct Pu {  // llama.cpp's llama_partial_utf8: a character begun but not finished
    uint32_t value = 0;
    int n_remain = 0;  // bytes still to come; negative: the bytes were not UTF-8
  };

  size_t n = 0;                    // vocabulary size
  std::vector<std::string> piece;  // each token's text as llama.cpp's grammar reads it (cut at the first NUL)
  std::vector<uint8_t> dead;       // empty text, or one that starts with NUL: never allowed
  std::vector<uint32_t> cp_off;    // each token's code points when no character is pending, in cp_pool (n + 1 offsets)
  std::vector<uint32_t> cp_pool;
  std::map<uint32_t, std::vector<uint32_t>> cp_index;  // each code point the vocabulary holds: the tokens that contain it
  std::vector<Pu> end_pu;          // the pending character after it
  std::vector<uint8_t> is_eog;
  std::vector<int32_t> eog;
};

// A parsed grammar and everything computed from it, shared by the requests that carry the same grammar text.
class Qwen4GrammarProgram;

class Qwen4ToolGrammar {
 public:
  // Throws std::invalid_argument if the grammar does not parse or has no rule "root".
  Qwen4ToolGrammar(std::shared_ptr<const Qwen4GrammarVocab> vocab, std::shared_ptr<Qwen4GrammarProgram> program);
  // The program of a grammar text (parsed once); `programs` caches them by text.
  static std::shared_ptr<Qwen4GrammarProgram> program(const std::string& gbnf, std::shared_ptr<const Qwen4GrammarVocab> vocab);

  // The token ids the grammar allows next, ascending (the end-of-generation ids included where the turn may end). The reference
  // stays valid until the next accept() or allowed().
  const std::vector<int32_t>& allowed();
  // Follows a token (the generation prompt's, then the generated ones); false (state unchanged) if it was not allowed.
  bool accept(int32_t id);
  // Follows a token without checking that it is allowed (the generation prompt's): false if the grammar cannot take it.
  bool accept_forced(int32_t id) { return advance(id); }

  // The turn may end here (an end-of-generation token is allowed).
  bool can_end() const;
  // An end-of-generation token was accepted.
  bool ended() const { return ended_; }

  size_t states() const;  // the number of stack sets the program has met (for the checks)

 private:
  bool advance(int32_t id);

  std::shared_ptr<const Qwen4GrammarVocab> v_;
  std::shared_ptr<Qwen4GrammarProgram> p_;
  uint32_t set_ = 0;
  Qwen4GrammarVocab::Pu pu_;
  bool ended_ = false;
  std::shared_ptr<const std::vector<int32_t>> allowed_;
};

}  // namespace eklow::serve
