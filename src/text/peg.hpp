// llama.cpp 59b71652's PEG parser combinators (common/peg-parser.{h,cpp}, common/trie.*), the subset its Qwen 4 parser
// (common/parsers/qwen3-coder.cpp) uses, ported so that eklow reads a model's output exactly as llama-server does: the same
// arena of parsers built in the same order (a rule's grammar name carries the id of the parser it came from), the same
// lenient partial parse, the same AST. Chat-level pieces (tags, the message mapper, the Qwen 4 parser itself) are
// output_parser_qwen4.*; the grammar side is tool_grammar_text_qwen4.*.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/json_value.hpp"

namespace eklow::text {
struct SchemaNode;  // tool_schema_qwen4.hpp
}

namespace eklow::text::peg {

constexpr int32_t kNullToken = -1;  // LLAMA_TOKEN_NULL

using Id = size_t;
constexpr Id kInvalid = ~size_t(0);

// common_parse_utf8_codepoint
struct Utf8 {
  enum Status { Success, Incomplete, Invalid } status;
  uint32_t codepoint;
  size_t bytes;
};
Utf8 parse_utf8(std::string_view s, size_t offset);

// common_trie: symbols are code points or tokens
struct Symbol {
  bool token = false;
  uint32_t value = 0;
  static Symbol cp(uint32_t c) { return {false, c}; }
  static Symbol tok(int32_t id) { return {true, uint32_t(id)}; }
  bool operator<(const Symbol& o) const { return token != o.token ? token < o.token : value < o.value; }
  bool operator==(const Symbol& o) const { return token == o.token && value == o.value; }
};

struct Trie {
  struct Node {
    std::map<Symbol, size_t> children;
    int32_t pattern = -1;
  };
  std::vector<Node> nodes;
  std::set<int32_t> tokens;
  Trie() { nodes.emplace_back(); }
  enum Match { NoMatch, Partial, Complete };
  struct Step {
    Utf8::Status status;
    Symbol symbol;
    size_t bytes;
  };
  Step next(std::string_view sv, const std::vector<int32_t>& token_map, size_t pos) const;
  Match check_at(std::string_view sv, const std::vector<int32_t>& token_map, size_t start) const;
  size_t extend(size_t node, Symbol ch);
  int32_t mark(size_t node, int32_t value);
};

enum class Result { Fail, Success, NeedMore };

struct InvalidUtf8 {
  size_t pos, len;
};

struct AstNode {
  size_t id;
  std::string rule, tag;
  size_t start, end;
  std::vector<size_t> children;
  bool partial = false;
  std::vector<InvalidUtf8> invalid_utf8;
};

struct ParseResult {
  Result type = Result::Fail;
  size_t start = 0, end = 0;
  std::vector<size_t> nodes;
  std::vector<InvalidUtf8> invalid_utf8;
  bool fail() const { return type == Result::Fail; }
  bool need_more() const { return type == Result::NeedMore; }
  bool success() const { return type == Result::Success; }
};

struct RecursionError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum Kind {
  K_EPS, K_END, K_LITERAL, K_TOKEN, K_SEQUENCE, K_CHOICE, K_REPEAT, K_AND, K_NOT, K_ANY, K_SPACE, K_CHARS, K_STRING, K_UNTIL,
  K_SCHEMA, K_RULE, K_REF, K_ATOMIC, K_TAG, K_GBNF
};

struct Branch {
  Id delimiter, rest = kInvalid;
};


struct Parser {
  Kind kind = K_EPS;
  std::string text;                  // literal, rule name, ref name, tag, gbnf grammar, chars pattern
  int32_t token = kNullToken;        // K_TOKEN
  std::vector<Id> children;          // sequence, choice
  Id child = kInvalid;               // repeat, and, not, schema, rule, atomic, tag, gbnf
  int min = 0, max = -1;             // repeat, chars
  char delimiter = 0;                // string
  // until
  std::vector<Branch> branches;
  bool include = false, optional = false;
  Id content = kInvalid;
  Trie matcher;
  // chars
  struct Range {
    uint32_t start, end;
  };
  std::vector<Range> ranges;
  bool negated = false;
  // rule
  bool trigger = false;
  Id start = kInvalid, rest = kInvalid;
  // schema
  std::shared_ptr<const void> doc;  // owner of node (a SchemaDocument)
  const eklow::text::SchemaNode* node = nullptr;
  bool raw = false;
};

class Arena {
 public:
  std::vector<Parser> parsers;
  std::unordered_map<std::string, Id> rules;
  Id root = kInvalid;
  std::unordered_map<std::string, int32_t> special_ids;  // the vocabulary's control and user-defined tokens, by text

  int32_t token_id(const std::string& text) const {
    auto it = special_ids.find(text);
    return it == special_ids.end() ? kNullToken : it->second;
  }
  const Parser& get(Id id) const { return parsers.at(id); }
  Id get_rule(const std::string& name) const;
  bool has_rule(const std::string& name) const { return rules.count(name) != 0; }
  void resolve_refs();
  Id resolve_ref(Id id) const {
    const Parser& p = parsers.at(id);
    return p.kind == K_REF ? get_rule(p.text) : id;
  }
};

struct Context {
  std::string input;
  std::vector<int32_t> tokens;  // the token id at each piece's first byte, kNullToken elsewhere; empty when no tokens are known
  bool lenient = false, complete = false;
  std::vector<AstNode> ast;
  std::vector<int> rule_depth;

  size_t add_node(const std::string& rule, const std::string& tag, size_t start, size_t end, std::vector<size_t> children,
                  bool partial, std::vector<InvalidUtf8> invalid);
  // pre-order visit of the nodes of a result
  void visit(const ParseResult& r, const std::function<void(const AstNode&)>& fn) const;
  // the node's text with every invalid UTF-8 run replaced by U+FFFD
  std::string sanitized_text(const AstNode& n) const;
};

ParseResult parse(const Arena& a, Context& ctx, Id id, size_t start);
inline ParseResult parse(const Arena& a, Context& ctx) {
  ctx.rule_depth.assign(a.parsers.size(), 0);
  return parse(a, ctx, a.root, 0);
}

std::string format_rule_name(const std::string& name);  // gbnf_format_rule_name

class Builder;

// A handle on a parser of a builder, with llama.cpp's operators: + a sequence, << a sequence with space() between, | a choice.
class P {
 public:
  P(Id id, Builder* b) : id_(id), b_(b) {}
  Id id() const { return id_; }
  Builder& builder() const { return *b_; }
  P operator+(const P& o) const;
  P operator<<(const P& o) const;
  P operator|(const P& o) const;
  P operator+(const std::string& s) const;
  P operator<<(const std::string& s) const;
  P operator|(const std::string& s) const;
  P& operator+=(const P& o);
  P& operator|=(const P& o);

 private:
  Id id_;
  Builder* b_;
};

inline P operator+(const std::string& s, const P& p);
inline P operator<<(const std::string& s, const P& p);
inline P operator|(const std::string& s, const P& p);

class Builder {
 public:
  Arena arena;

  Builder() = default;
  explicit Builder(std::unordered_map<std::string, int32_t> specials) { arena.special_ids = std::move(specials); }

  P wrap(Id id) { return P(id, this); }
  P add(Parser p) {
    arena.parsers.push_back(std::move(p));
    return wrap(arena.parsers.size() - 1);
  }
  P eps();
  P end();
  P literal(const std::string& s);
  P token(const std::string& piece);
  P sequence(const std::vector<Id>& ids);
  P sequence(const std::vector<P>& ps);
  P choice(const std::vector<Id>& ids);
  P choice(const std::vector<P>& ps);
  P choice() { return choice(std::vector<Id>{}); }
  P one_or_more(const P& p) { return repeat(p, 1, -1); }
  P zero_or_more(const P& p) { return repeat(p, 0, -1); }
  P optional(const P& p) { return repeat(p, 0, 1); }
  P repeat(const P& p, int min, int max);
  P peek(const P& p);
  P negate(const P& p);
  P any();
  P chars(const std::string& classes, int min = 1, int max = -1);
  P ref(const std::string& name);
  P space();
  P until(const std::string& delimiter) { return until_one_of({delimiter}); }
  P until_one_of(const std::vector<std::string>& delimiters);
  P until(const P& delimiter);
  P rest() { return until_one_of({}); }
  P through(const P& content, const std::vector<Branch>& branches, bool optional = false);
  P through(const P& content, const P& delimiter) { return through(content, std::vector<Branch>{{delimiter.id()}}); }
  P string_content(char delimiter);
  P rule(const std::string& name, const P& p, bool trigger = false);
  P rule(const std::string& name, const std::function<P()>& fn, bool trigger = false);
  P trigger_rule(const std::string& name, const P& start, const P& rest);
  P atomic(const P& p);
  P tag(const std::string& tag, const P& p);
  P gbnf(const P& p, const std::string& grammar);
  P schema(const P& p, const std::string& name, std::shared_ptr<const void> doc, const eklow::text::SchemaNode& node, bool raw = false);
  P json();
  P json_object();
  P json_array();
  P json_string();
  P json_number();
  P json_bool();
  P json_null();
  void set_root(const P& p) { arena.root = p.id(); }
  Arena build();
};

inline P operator+(const std::string& s, const P& p) { return p.builder().literal(s) + p; }
inline P operator<<(const std::string& s, const P& p) { return p.builder().literal(s) << p; }
inline P operator|(const std::string& s, const P& p) { return p.builder().literal(s) | p; }

}  // namespace eklow::text::peg
