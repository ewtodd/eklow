#include "serve/tool_grammar_qwen4.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace eklow::serve {

bool g_grammar_old_pass = false;

using Pu = Qwen4GrammarVocab::Pu;

namespace {

// llama.cpp's llama_gretype
enum GType : uint8_t {
  G_END = 0, G_ALT, G_RULE_REF, G_CHAR, G_CHAR_NOT, G_CHAR_RNG_UPPER, G_CHAR_ALT, G_CHAR_ANY, G_TOKEN, G_TOKEN_NOT, G_TOKEN_ALT,
  G_TOKEN_RNG_UPPER,
};

struct Elem {
  GType type;
  uint32_t value;
};
using Rule = std::vector<Elem>;

constexpr uint64_t kMaxRepetition = 2000;
constexpr int kRecursiveLimit = 256;

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_word(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || is_digit(c); }

// decode_utf8 of the grammar parser: assumes valid UTF-8 and checks for overrun
std::pair<uint32_t, const char*> decode_utf8(const char* src) {
  static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
  const uint8_t first = uint8_t(*src);
  const int len = lookup[first >> 4];
  const uint8_t mask = uint8_t((1 << (8 - len)) - 1);
  uint32_t value = first & mask;
  const char* end = src + len;
  const char* pos = src + 1;
  for (; pos < end && *pos; ++pos) value = (value << 6) + (uint8_t(*pos) & 0x3F);
  return {value, pos};
}

std::pair<uint32_t, const char*> parse_hex(const char* src, int size) {
  const char* pos = src;
  const char* end = src + size;
  uint32_t value = 0;
  for (; pos < end && *pos; ++pos) {
    value <<= 4;
    const char c = *pos;
    if (c >= 'a' && c <= 'f') value += uint32_t(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') value += uint32_t(c - 'A' + 10);
    else if (c >= '0' && c <= '9') value += uint32_t(c - '0');
    else break;
  }
  if (pos != end) throw std::invalid_argument("expecting " + std::to_string(size) + " hex chars at " + src);
  return {value, pos};
}

const char* parse_space(const char* src, bool newline_ok) {
  const char* pos = src;
  while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
    if (*pos == '#') {
      while (*pos && *pos != '\r' && *pos != '\n') ++pos;
    } else {
      ++pos;
    }
  }
  return pos;
}

const char* parse_name(const char* src) {
  const char* pos = src;
  while (is_word(*pos)) ++pos;
  if (pos == src) throw std::invalid_argument(std::string("expecting name at ") + src);
  return pos;
}

const char* parse_int(const char* src) {
  const char* pos = src;
  while (is_digit(*pos)) ++pos;
  if (pos == src) throw std::invalid_argument(std::string("expecting integer at ") + src);
  return pos;
}

std::pair<uint32_t, const char*> parse_char(const char* src) {
  if (*src == '\\') {
    switch (src[1]) {
      case 'x': return parse_hex(src + 2, 2);
      case 'u': return parse_hex(src + 2, 4);
      case 'U': return parse_hex(src + 2, 8);
      case 't': return {'\t', src + 2};
      case 'r': return {'\r', src + 2};
      case 'n': return {'\n', src + 2};
      case '\\':
      case '"':
      case '[':
      case ']':
      case '-': return {uint32_t(src[1]), src + 2};
      default: throw std::invalid_argument(std::string("unknown escape at ") + src);
    }
  } else if (*src) {
    return decode_utf8(src);
  }
  throw std::invalid_argument("unexpected end of input");
}

std::pair<uint32_t, const char*> parse_token_id(const char* src) {
  const char* end = parse_int(src);
  const unsigned long id = std::stoul(std::string(src, size_t(end - src)));
  if (id > 0xFFFFFFFFul) throw std::invalid_argument(std::string("parsed token id is too big at ") + src);
  return {uint32_t(id), end};
}

const char* parse_token(const char* src, GType type, Rule& rule) {
  const char* pos = src;
  if (*pos != '<') throw std::invalid_argument(std::string("expecting '<' at ") + pos);
  ++pos;
  if (*pos != '[') throw std::invalid_argument("grammar: tokens by name are not supported, only <[id,...]>");
  ++pos;
  const size_t start = rule.size();
  while (true) {
    auto id_pair = parse_token_id(pos);
    const uint32_t token_id = id_pair.first;
    pos = id_pair.second;
    rule.push_back({rule.size() == start ? type : G_TOKEN_ALT, token_id});
    if (*pos == '-') {
      ++pos;
      auto end_pair = parse_token_id(pos);
      if (end_pair.first < token_id) throw std::invalid_argument(std::string("invalid token range at ") + pos);
      pos = end_pair.second;
      rule.push_back({G_TOKEN_RNG_UPPER, end_pair.first});
    }
    if (*pos != ',') break;
    ++pos;
  }
  if (*pos != ']') throw std::invalid_argument(std::string("expecting ']' at ") + pos);
  ++pos;
  if (*pos != '>') throw std::invalid_argument(std::string("expecting '>' at ") + pos);
  return pos + 1;
}

struct Parser {
  std::map<std::string, uint32_t> symbol_ids;
  std::vector<Rule> rules;

  uint32_t get_symbol_id(const char* src, size_t len) {
    const uint32_t next = uint32_t(symbol_ids.size());
    return symbol_ids.emplace(std::string(src, len), next).first->second;
  }
  uint32_t generate_symbol_id(const std::string& base) {
    const uint32_t next = uint32_t(symbol_ids.size());
    symbol_ids[base + '_' + std::to_string(next)] = next;
    return next;
  }
  void add_rule(uint32_t id, const Rule& rule) {
    if (rules.size() <= id) rules.resize(id + 1);
    rules[id] = rule;
  }

  const char* parse_alternates(const char* src, const std::string& rule_name, uint32_t rule_id, bool is_nested, uint32_t depth) {
    Rule rule;
    const char* pos = parse_sequence(src, rule_name, rule, is_nested, depth);
    while (*pos == '|') {
      rule.push_back({G_ALT, 0});
      pos = parse_space(pos + 1, true);
      pos = parse_sequence(pos, rule_name, rule, is_nested, depth);
    }
    rule.push_back({G_END, 0});
    add_rule(rule_id, rule);
    return pos;
  }

  const char* parse_sequence(const char* src, const std::string& rule_name, Rule& rule, bool is_nested, uint32_t depth) {
    size_t last_sym_start = rule.size();
    const char* pos = src;
    uint64_t n_prev_rules = 1;

    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
      if (min_times > max_times) throw std::invalid_argument("min_times cannot be greater than max_times");
      const bool no_max = max_times == UINT64_MAX;
      if (last_sym_start == rule.size()) throw std::invalid_argument(std::string("expecting preceding item to */+/?/{ at ") + pos);
      Rule prev_rule(rule.begin() + long(last_sym_start), rule.end());
      uint64_t total_rules = 1;
      if (!no_max && max_times > 0) total_rules = max_times;
      else if (min_times > 0) total_rules = min_times;
      if (n_prev_rules * total_rules > kMaxRepetition)
        throw std::invalid_argument("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults");
      if (min_times == 0) {
        rule.resize(last_sym_start);
      } else {
        for (uint64_t i = 1; i < min_times; ++i) rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
      }
      uint32_t last_rec_rule_id = 0;
      const uint64_t n_opt = no_max ? 1 : max_times - min_times;
      Rule rec_rule(prev_rule);
      for (uint64_t i = 0; i < n_opt; ++i) {
        rec_rule.resize(prev_rule.size());
        const uint32_t rec_rule_id = generate_symbol_id(rule_name);
        if (i > 0 || no_max) rec_rule.push_back({G_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
        rec_rule.push_back({G_ALT, 0});
        rec_rule.push_back({G_END, 0});
        add_rule(rec_rule_id, rec_rule);
        last_rec_rule_id = rec_rule_id;
      }
      if (n_opt > 0) rule.push_back({G_RULE_REF, last_rec_rule_id});
      n_prev_rules *= total_rules;
    };

    while (*pos) {
      if (*pos == '"') {
        ++pos;
        last_sym_start = rule.size();
        n_prev_rules = 1;
        while (*pos != '"') {
          if (!*pos) throw std::invalid_argument("unexpected end of input");
          auto cp = parse_char(pos);
          pos = cp.second;
          rule.push_back({G_CHAR, cp.first});
        }
        pos = parse_space(pos + 1, is_nested);
      } else if (*pos == '[') {
        ++pos;
        GType start_type = G_CHAR;
        if (*pos == '^') {
          ++pos;
          start_type = G_CHAR_NOT;
        }
        last_sym_start = rule.size();
        n_prev_rules = 1;
        while (*pos != ']') {
          if (!*pos) throw std::invalid_argument("unexpected end of input");
          auto cp = parse_char(pos);
          pos = cp.second;
          const GType type = last_sym_start < rule.size() ? G_CHAR_ALT : start_type;
          rule.push_back({type, cp.first});
          if (pos[0] == '-' && pos[1] != ']') {
            if (!pos[1]) throw std::invalid_argument("unexpected end of input");
            auto end = parse_char(pos + 1);
            pos = end.second;
            rule.push_back({G_CHAR_RNG_UPPER, end.first});
          }
        }
        pos = parse_space(pos + 1, is_nested);
      } else if (*pos == '<' || *pos == '!') {
        GType type = G_TOKEN;
        if (*pos == '!') {
          type = G_TOKEN_NOT;
          ++pos;
        }
        last_sym_start = rule.size();
        n_prev_rules = 1;
        const char* end = parse_token(pos, type, rule);
        pos = parse_space(end, is_nested);
      } else if (is_word(*pos)) {
        const char* name_end = parse_name(pos);
        const uint32_t ref = get_symbol_id(pos, size_t(name_end - pos));
        pos = parse_space(name_end, is_nested);
        last_sym_start = rule.size();
        n_prev_rules = 1;
        rule.push_back({G_RULE_REF, ref});
      } else if (*pos == '(') {
        if (depth >= uint32_t(kRecursiveLimit)) throw std::invalid_argument("grammar recursion depth limit exceeded");
        pos = parse_space(pos + 1, true);
        const uint32_t n_before = uint32_t(symbol_ids.size());
        const uint32_t sub = generate_symbol_id(rule_name);
        pos = parse_alternates(pos, rule_name, sub, true, depth + 1);
        n_prev_rules = std::max(1u, uint32_t(symbol_ids.size()) - n_before);
        last_sym_start = rule.size();
        rule.push_back({G_RULE_REF, sub});
        if (*pos != ')') throw std::invalid_argument(std::string("expecting ')' at ") + pos);
        pos = parse_space(pos + 1, is_nested);
      } else if (*pos == '.') {
        last_sym_start = rule.size();
        n_prev_rules = 1;
        rule.push_back({G_CHAR_ANY, 0});
        pos = parse_space(pos + 1, is_nested);
      } else if (*pos == '*') {
        pos = parse_space(pos + 1, is_nested);
        handle_repetitions(0, UINT64_MAX);
      } else if (*pos == '+') {
        pos = parse_space(pos + 1, is_nested);
        handle_repetitions(1, UINT64_MAX);
      } else if (*pos == '?') {
        pos = parse_space(pos + 1, is_nested);
        handle_repetitions(0, 1);
      } else if (*pos == '{') {
        pos = parse_space(pos + 1, is_nested);
        if (!is_digit(*pos)) throw std::invalid_argument(std::string("expecting an int at ") + pos);
        const char* int_end = parse_int(pos);
        const uint64_t min_times = std::stoull(std::string(pos, size_t(int_end - pos)));
        pos = parse_space(int_end, is_nested);
        uint64_t max_times = UINT64_MAX;
        if (*pos == '}') {
          max_times = min_times;
          pos = parse_space(pos + 1, is_nested);
        } else if (*pos == ',') {
          pos = parse_space(pos + 1, is_nested);
          if (is_digit(*pos)) {
            const char* e = parse_int(pos);
            max_times = std::stoull(std::string(pos, size_t(e - pos)));
            pos = parse_space(e, is_nested);
          }
          if (*pos != '}') throw std::invalid_argument(std::string("expecting '}' at ") + pos);
          pos = parse_space(pos + 1, is_nested);
        } else {
          throw std::invalid_argument(std::string("expecting ',' at ") + pos);
        }
        if (min_times > kMaxRepetition) throw std::invalid_argument("number of repetitions exceeds sane defaults");
        if (max_times != UINT64_MAX && max_times > kMaxRepetition) max_times = UINT64_MAX;
        if (max_times < min_times) throw std::invalid_argument("incorrect number of repetitions");
        handle_repetitions(min_times, max_times);
      } else {
        break;
      }
    }
    return pos;
  }

  const char* parse_rule(const char* src) {
    const char* name_end = parse_name(src);
    const char* pos = parse_space(name_end, false);
    const size_t name_len = size_t(name_end - src);
    const uint32_t rule_id = get_symbol_id(src, name_len);
    const std::string name(src, name_len);
    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) throw std::invalid_argument(std::string("expecting ::= at ") + pos);
    pos = parse_space(pos + 3, true);
    pos = parse_alternates(pos, name, rule_id, false, 0);
    if (*pos == '\r') pos += pos[1] == '\n' ? 2 : 1;
    else if (*pos == '\n') ++pos;
    else if (*pos) throw std::invalid_argument(std::string("expecting newline or end at ") + pos);
    return parse_space(pos, true);
  }

  void parse(const char* src) {
    const char* pos = parse_space(src, true);
    while (*pos) pos = parse_rule(pos);
    for (const auto& rule : rules) {
      if (rule.empty()) throw std::invalid_argument("Undefined rule");
      for (const auto& e : rule)
        if (e.type == G_RULE_REF && (e.value >= rules.size() || rules[e.value].empty())) throw std::invalid_argument("Undefined rule identifier");
    }
  }
};

}  // namespace

// ---- the program ----------------------------------------------------------------------------------------------------------------

class Qwen4GrammarProgram {
 public:
  using Stack = std::vector<uint32_t>;  // element indices; the top is the back

  Qwen4GrammarProgram(const std::string& gbnf, std::shared_ptr<const Qwen4GrammarVocab> vocab) : vocab_(std::move(vocab)) {
    Parser parser;
    try {
      parser.parse(gbnf.c_str());
    } catch (const std::exception& e) {
      throw std::invalid_argument(std::string("grammar: ") + e.what());
    }
    auto root = parser.symbol_ids.find("root");
    if (parser.rules.empty() || root == parser.symbol_ids.end()) throw std::invalid_argument("grammar: no rule root");
    rule_start_.resize(parser.rules.size());
    for (size_t i = 0; i < parser.rules.size(); ++i) {
      rule_start_[i] = uint32_t(elems_.size());
      elems_.insert(elems_.end(), parser.rules[i].begin(), parser.rules[i].end());
    }
    // the tokens the grammar names (llama.cpp's opaque tokens)
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto& rule : parser.rules)
      for (size_t i = 0; i < rule.size(); ++i) {
        const auto t = rule[i].type;
        if (t == G_TOKEN || t == G_TOKEN_NOT || t == G_TOKEN_ALT) {
          const bool range = i + 1 < rule.size() && rule[i + 1].type == G_TOKEN_RNG_UPPER;
          ranges.emplace_back(rule[i].value, range ? rule[i + 1].value : rule[i].value);
        }
      }
    std::sort(ranges.begin(), ranges.end());
    for (const auto& r : ranges) {
      if (!opaque_.empty() && r.first <= uint64_t(opaque_.back().second) + 1) opaque_.back().second = std::max(opaque_.back().second, r.second);
      else opaque_.push_back(r);
    }
    // the initial stacks: the alternates of root
    std::vector<Stack> stacks;
    uint32_t pos = rule_start_[root->second];
    while (true) {
      Stack st;
      if (!end_of_sequence(pos)) st.push_back(pos);
      advance(st, stacks);
      while (!end_of_sequence(pos)) ++pos;
      if (elems_[pos].type == G_ALT) ++pos;
      else break;
    }
    start_ = intern(std::move(stacks));
  }

  bool is_opaque(int32_t id) const {
    const uint32_t u = uint32_t(id);
    auto it = std::upper_bound(opaque_.begin(), opaque_.end(), std::make_pair(u, UINT32_MAX));
    return it != opaque_.begin() && std::prev(it)->second >= u;
  }

  uint32_t start() const { return start_; }

  // ---- stack sets, interned
  uint32_t intern(std::vector<Stack> stacks) {
    std::sort(stacks.begin(), stacks.end());
    stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
    std::string key;
    for (const auto& s : stacks) {
      for (uint32_t e : s) key.append(reinterpret_cast<const char*>(&e), 4);
      key.append("\xff\xff\xff\xff", 4);
    }
    auto it = ids_.find(key);
    if (it != ids_.end()) return it->second;
    const uint32_t id = uint32_t(sets_.size());
    sets_.push_back(std::move(stacks));
    ids_.emplace(std::move(key), id);
    return id;
  }
  const std::vector<Stack>& set(uint32_t id) const { return sets_[id]; }
  size_t n_sets() const { return sets_.size(); }

  bool can_end(uint32_t id) const {
    for (const auto& s : sets_[id])
      if (s.empty()) return true;
    return false;
  }

  // The set after a code point (llama_grammar_accept: the stacks whose top is a character element that matches it).
  uint32_t step_cp(uint32_t id, uint32_t cp) {
    const uint64_t key = uint64_t(id) << 32 | cp;
    auto it = cp_memo_.find(key);
    if (it != cp_memo_.end()) return it->second;
    std::vector<Stack> next;
    for (const auto& stack : sets_[id]) {
      if (stack.empty()) continue;
      const uint32_t pos = stack.back();
      if (elems_[pos].type == G_TOKEN || elems_[pos].type == G_TOKEN_NOT) continue;
      auto m = match_char(pos, cp);
      if (m.first) {
        Stack ns(stack.begin(), stack.end() - 1);
        if (!end_of_sequence(m.second)) ns.push_back(m.second);
        advance(ns, next);
      }
    }
    const uint32_t out = intern(std::move(next));
    cp_memo_[key] = out;
    return out;
  }

  // The set after a token a rule names: the stacks whose top is a token element that matches the id.
  uint32_t step_token(uint32_t id, int32_t token) {
    const uint64_t key = uint64_t(id) << 32 | uint32_t(token);
    auto it = tok_memo_.find(key);
    if (it != tok_memo_.end()) return it->second;
    std::vector<Stack> next;
    for (const auto& stack : sets_[id]) {
      if (stack.empty()) continue;
      const uint32_t pos = stack.back();
      if (elems_[pos].type != G_TOKEN && elems_[pos].type != G_TOKEN_NOT) continue;
      auto m = match_token(pos, token);
      if (m.first) {
        Stack ns(stack.begin(), stack.end() - 1);
        if (!end_of_sequence(m.second)) ns.push_back(m.second);
        advance(ns, next);
      }
    }
    const uint32_t out = intern(std::move(next));
    tok_memo_[key] = out;
    return out;
  }

  // Whether a stack of the set can end a token's code points here (the token ended after `partial`): the checks reject_step makes at
  // the depth where the code points run out.
  bool ends_here(uint32_t id, const Pu& partial) const {
    for (const auto& stack : sets_[id]) {
      if (stack.empty()) {
        if (partial.n_remain == 0) return true;
        continue;
      }
      const uint32_t pos = stack.back();
      if (elems_[pos].type == G_TOKEN || elems_[pos].type == G_TOKEN_NOT) {
        if (partial.n_remain == 0) return true;
        continue;
      }
      if (partial.n_remain == 0 || match_partial_char(pos, partial)) return true;
    }
    return false;
  }

  // Whether any stack of the set has a token element on top (only then can a token be named by id).
  bool has_token_stack(uint32_t id) const {
    for (const auto& stack : sets_[id]) {
      if (stack.empty()) continue;
      const uint32_t pos = stack.back();
      if (elems_[pos].type == G_TOKEN || elems_[pos].type == G_TOKEN_NOT) return true;
    }
    return false;
  }

  bool has_token_top(uint32_t id, int32_t token, const Pu& partial) const {
    if (partial.n_remain < 0) return false;
    for (const auto& stack : sets_[id]) {
      if (stack.empty()) continue;
      const uint32_t pos = stack.back();
      if ((elems_[pos].type == G_TOKEN || elems_[pos].type == G_TOKEN_NOT) && match_token(pos, token).first) return true;
    }
    return false;
  }

  // ---- loop states: a state whose every step on a code point of the vocabulary stays in it or dies (free text inside a string, say). The tokens it
  // allows are then all those whose code points avoid the dying ones, so its set costs the tokens that contain such a code point, not a pass that steps
  // every token. loop_exits is the dying code points (null if some step leaves the state, or too many die). Code points the grammar's character
  // elements cannot tell apart (between two of their boundaries) step alike, so one step a class judges them all.
  const std::vector<uint32_t>* loop_exits(uint32_t id) {
    auto it = loops_.find(id);
    if (it != loops_.end()) return it->second.first ? &it->second.second : nullptr;
    if (!bounds_ready_) {
      for (const Elem& e : elems_)
        if (e.type == G_CHAR || e.type == G_CHAR_NOT || e.type == G_CHAR_RNG_UPPER || e.type == G_CHAR_ALT) bounds_.push_back(e.value), bounds_.push_back(e.value + 1);
      std::sort(bounds_.begin(), bounds_.end());
      bounds_.erase(std::unique(bounds_.begin(), bounds_.end()), bounds_.end());
      bounds_ready_ = true;
    }
    const auto& index = vocab_->cp_index;
    std::vector<uint32_t> exits;
    bool ok = true;
    for (auto cur = index.begin(); cur != index.end() && ok;) {
      const uint32_t cp = cur->first;
      const size_t cls = size_t(std::upper_bound(bounds_.begin(), bounds_.end(), cp) - bounds_.begin());
      const auto end = cls < bounds_.size() ? index.lower_bound(bounds_[cls]) : index.end();  // this class's code points: [cur, end)
      const uint32_t nx = step_cp(id, cp);
      if (nx != id) {
        if (!sets_[nx].empty()) ok = false;
        else
          for (auto k = cur; k != end; ++k) exits.push_back(k->first);
        if (exits.size() > 256) ok = false;
      }
      cur = end;
    }
    auto& slot = loops_[id];
    slot.first = ok;
    if (ok) slot.second = std::move(exits);
    return ok ? &slot.second : nullptr;
  }
  void mark_opaque(std::vector<uint8_t>& mark) const {
    for (const auto& [lo, hi] : opaque_)
      for (uint64_t t = lo; t <= hi && t < mark.size(); ++t) mark[t] = 0;
  }

  std::mutex mu;  // guards the memos and the interning, and the allowed cache
  std::unordered_map<std::string, std::shared_ptr<const std::vector<int32_t>>> allowed_cache;
  size_t cached_ids = 0;

  const Qwen4GrammarVocab& vocab() const { return *vocab_; }

 private:
  std::shared_ptr<const Qwen4GrammarVocab> vocab_;
  std::vector<Elem> elems_;
  std::vector<uint32_t> rule_start_;
  std::vector<std::pair<uint32_t, uint32_t>> opaque_;
  std::unordered_map<uint32_t, std::pair<bool, std::vector<uint32_t>>> loops_;
  std::vector<uint32_t> bounds_;
  bool bounds_ready_ = false;
  std::vector<std::vector<Stack>> sets_;
  std::unordered_map<std::string, uint32_t> ids_;
  std::unordered_map<uint64_t, uint32_t> cp_memo_, tok_memo_;
  uint32_t start_ = 0;

  bool end_of_sequence(uint32_t pos) const { return elems_[pos].type == G_END || elems_[pos].type == G_ALT; }

  std::pair<bool, uint32_t> match_char(uint32_t pos, uint32_t chr) const {
    bool found = false;
    const bool positive = elems_[pos].type == G_CHAR || elems_[pos].type == G_CHAR_ANY;
    do {
      if (elems_[pos + 1].type == G_CHAR_RNG_UPPER) {
        found = found || (elems_[pos].value <= chr && chr <= elems_[pos + 1].value);
        pos += 2;
      } else if (elems_[pos].type == G_CHAR_ANY) {
        found = true;
        pos += 1;
      } else {
        found = found || elems_[pos].value == chr;
        pos += 1;
      }
    } while (elems_[pos].type == G_CHAR_ALT);
    return {found == positive, pos};
  }

  bool match_partial_char(uint32_t pos, const Pu& partial) const {
    const bool positive = elems_[pos].type == G_CHAR || elems_[pos].type == G_CHAR_ANY;
    const uint32_t value = partial.value;
    const int n_remain = partial.n_remain;
    if (n_remain < 0 || (n_remain == 1 && value < 2)) return false;
    uint32_t low = value << (n_remain * 6);
    const uint32_t high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) {
      if (n_remain == 2) low = 1u << 11;
      else if (n_remain == 3) low = 1u << 16;
    }
    do {
      if (elems_[pos + 1].type == G_CHAR_RNG_UPPER) {
        if (elems_[pos].value <= high && low <= elems_[pos + 1].value) return positive;
        pos += 2;
      } else if (elems_[pos].type == G_CHAR_ANY) {
        return true;
      } else {
        if (low <= elems_[pos].value && elems_[pos].value <= high) return positive;
        pos += 1;
      }
    } while (elems_[pos].type == G_CHAR_ALT);
    return !positive;
  }

  std::pair<bool, uint32_t> match_token(uint32_t pos, int32_t token) const {
    const bool positive = elems_[pos].type == G_TOKEN;
    const uint32_t id = uint32_t(token);
    bool found = false;
    do {
      if (elems_[pos + 1].type == G_TOKEN_RNG_UPPER) {
        found = found || (elems_[pos].value <= id && id <= elems_[pos + 1].value);
        pos += 2;
      } else {
        found = found || elems_[pos].value == id;
        pos += 1;
      }
    } while (elems_[pos].type == G_TOKEN_ALT);
    return {found == positive, pos};
  }

  // llama_grammar_advance_stack: a stack into the stacks that end at a terminal element
  void advance(const Stack& stack, std::vector<Stack>& out) const {
    std::vector<Stack> todo{stack};
    std::set<Stack> seen;
    while (!todo.empty()) {
      Stack cur = std::move(todo.back());
      todo.pop_back();
      if (!seen.insert(cur).second) continue;
      if (cur.empty()) {
        if (std::find(out.begin(), out.end(), cur) == out.end()) out.push_back(cur);
        continue;
      }
      const uint32_t pos = cur.back();
      switch (elems_[pos].type) {
        case G_RULE_REF: {
          uint32_t sub = rule_start_[elems_[pos].value];
          do {
            Stack next(cur.begin(), cur.end() - 1);
            if (!end_of_sequence(pos + 1)) next.push_back(pos + 1);
            if (!end_of_sequence(sub)) next.push_back(sub);
            todo.push_back(std::move(next));
            while (!end_of_sequence(sub)) ++sub;
            if (elems_[sub].type == G_ALT) ++sub;
            else break;
          } while (true);
          break;
        }
        case G_CHAR:
        case G_CHAR_NOT:
        case G_CHAR_ANY:
        case G_TOKEN:
        case G_TOKEN_NOT:
          if (std::find(out.begin(), out.end(), cur) == out.end()) out.push_back(cur);
          break;
        default: throw std::logic_error("grammar: a stack stopped inside an element");
      }
    }
  }
};

// ---- the vocabulary -----------------------------------------------------------------------------------------------------------

namespace {

// llama_grammar_decode_utf8 over a piece with `partial` pending: the code points (without the terminating 0), the pending character after
Pu decode(const std::string& src, Pu partial, std::vector<uint32_t>& out) {
  static const int lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
  out.clear();
  const char* pos = src.c_str();
  uint32_t value = partial.value;
  int n_remain = partial.n_remain;
  while (*pos != 0 && n_remain > 0) {
    const uint8_t next = uint8_t(*pos);
    if ((next >> 6) != 2) {
      out.push_back(0);
      out.pop_back();
      return Pu{0, -1};
    }
    value = (value << 6) + (next & 0x3F);
    ++pos;
    --n_remain;
  }
  if (partial.n_remain > 0 && n_remain == 0) out.push_back(value);
  while (*pos != 0) {
    const uint8_t first = uint8_t(*pos);
    n_remain = lookup[first >> 4] - 1;
    if (n_remain < 0) {
      out.clear();
      return Pu{0, n_remain};
    }
    const uint8_t mask = uint8_t((1 << (7 - n_remain)) - 1);
    value = first & mask;
    ++pos;
    while (*pos != 0 && n_remain > 0) {
      value = (value << 6) + (uint8_t(*pos) & 0x3F);
      ++pos;
      --n_remain;
    }
    if (n_remain == 0) out.push_back(value);
  }
  return Pu{value, n_remain};
}

}  // namespace

Qwen4GrammarVocab::Qwen4GrammarVocab(const text::QwenTokenizer& tok, std::vector<int32_t> eog_ids) : eog(std::move(eog_ids)) {
  n = tok.size();
  piece.resize(n);
  dead.assign(n, 0);
  cp_off.assign(n + 1, 0);
  end_pu.resize(n);
  is_eog.assign(n, 0);
  for (int32_t e : eog)
    if (size_t(e) < n) is_eog[size_t(e)] = 1;
  std::vector<uint32_t> cps;
  for (size_t id = 0; id < n; ++id) {
    std::string b = tok.bytes(int32_t(id));
    const bool empty_or_nul = b.empty() || b[0] == 0;
    if (const size_t z = b.find('\0'); z != std::string::npos) b.resize(z);
    piece[id] = std::move(b);
    dead[id] = empty_or_nul;
    end_pu[id] = decode(piece[id], Pu{}, cps);
    cp_off[id] = uint32_t(cp_pool.size());
    cp_pool.insert(cp_pool.end(), cps.begin(), cps.end());
  }
  cp_off[n] = uint32_t(cp_pool.size());
  // the tokens holding each code point (ascending ids, each once)
  for (size_t id = 0; id < n; ++id)
    for (uint32_t k = cp_off[id]; k < cp_off[id + 1]; ++k) {
      auto& l = cp_index[cp_pool[k]];
      if (l.empty() || l.back() != uint32_t(id)) l.push_back(uint32_t(id));
    }
}

// ---- the grammar ---------------------------------------------------------------------------------------------------------------

std::shared_ptr<Qwen4GrammarProgram> Qwen4ToolGrammar::program(const std::string& gbnf, std::shared_ptr<const Qwen4GrammarVocab> vocab) {
  return std::make_shared<Qwen4GrammarProgram>(gbnf, std::move(vocab));
}

Qwen4ToolGrammar::Qwen4ToolGrammar(std::shared_ptr<const Qwen4GrammarVocab> vocab, std::shared_ptr<Qwen4GrammarProgram> program)
    : v_(std::move(vocab)), p_(std::move(program)) {
  set_ = p_->start();
}

bool Qwen4ToolGrammar::can_end() const {
  std::lock_guard<std::mutex> lock(p_->mu);
  return p_->can_end(set_);
}

size_t Qwen4ToolGrammar::states() const {
  std::lock_guard<std::mutex> lock(p_->mu);
  return p_->n_sets();
}

const std::vector<int32_t>& Qwen4ToolGrammar::allowed() {
  if (allowed_) return *allowed_;
  std::lock_guard<std::mutex> lock(p_->mu);
  std::string key(reinterpret_cast<const char*>(&set_), 4);
  key.append(reinterpret_cast<const char*>(&pu_.value), 4);
  key.append(reinterpret_cast<const char*>(&pu_.n_remain), 4);
  auto it = p_->allowed_cache.find(key);
  if (it != p_->allowed_cache.end()) {
    allowed_ = it->second;
    return *allowed_;
  }
  const Qwen4GrammarVocab& v = *v_;
  auto out = std::make_shared<std::vector<int32_t>>();
  static const bool glog = std::getenv("EKLOW_GRAMMAR_LOG") != nullptr;  // each cold pass over the vocabulary, timed
  const auto pass_t0 = std::chrono::steady_clock::now();
  const bool end_ok = p_->can_end(set_);
  std::vector<uint32_t> cps;
  // The pass over the vocabulary is the cost of a state met for the first time. Most code points are ASCII and most steps stay in the same set:
  // a table of the next set per (set, ASCII code point), built as met, replaces the memo's hash lookup, and the token elements are looked at only
  // when a stack has one on top.
  const bool old_pass = g_grammar_old_pass || std::getenv("EKLOW_GRAMMAR_OLD") != nullptr;  // for A/B timing and the equivalence check: the pass as it was
  const bool tok_top = old_pass || p_->has_token_stack(set_);
  bool fast = false;
  if (!old_pass && !tok_top && pu_.n_remain == 0) {
    if (const std::vector<uint32_t>* exits = p_->loop_exits(set_)) {
      std::vector<uint8_t> mark(v.n, 1);
      for (uint32_t cp : *exits)
        for (uint32_t t : v.cp_index.at(cp)) mark[t] = 0;
      p_->mark_opaque(mark);
      std::map<std::pair<uint32_t, int>, bool> ends;  // by the pending character a token ends with
      const bool ends0 = p_->ends_here(set_, Pu{});
      out->reserve(v.n);
      for (size_t id = 0; id < v.n; ++id) {
        if (v.is_eog[id]) {
          if (end_ok) out->push_back(int32_t(id));
          continue;
        }
        if (v.dead[id] || !mark[id]) continue;
        const Pu endp = v.end_pu[id];
        if (endp.n_remain == 0) {
          if (ends0) out->push_back(int32_t(id));
          continue;
        }
        auto e = ends.find({endp.value, endp.n_remain});
        if (e == ends.end()) e = ends.emplace(std::make_pair(endp.value, endp.n_remain), p_->ends_here(set_, endp)).first;
        if (e->second) out->push_back(int32_t(id));
      }
      fast = true;
    }
  }
  std::unordered_map<uint32_t, std::vector<uint32_t>> tabs;
  uint32_t tab_state = UINT32_MAX;
  std::vector<uint32_t>* tab = nullptr;
  auto step = [&](uint32_t cur, uint32_t cp) -> uint32_t {
    if (old_pass || cp >= 128) return p_->step_cp(cur, cp);
    if (cur != tab_state) {
      auto& t = tabs[cur];
      if (t.empty()) t.assign(128, UINT32_MAX);
      tab = &t, tab_state = cur;
    }
    uint32_t& n = (*tab)[cp];
    if (n == UINT32_MAX) n = p_->step_cp(cur, cp);
    return n;
  };
  for (size_t id = 0; !fast && id < v.n; ++id) {
    if (v.is_eog[id]) {
      if (end_ok) out->push_back(int32_t(id));
      continue;
    }
    if (v.dead[id]) continue;
    const uint32_t* c;
    size_t nc;
    Pu endp;
    if (pu_.n_remain == 0) {
      c = v.cp_pool.data() + v.cp_off[id];
      nc = v.cp_off[id + 1] - v.cp_off[id];
      endp = v.end_pu[id];
    } else {
      endp = decode(v.piece[id], pu_, cps);
      c = cps.data();
      nc = cps.size();
    }
    // a token a rule names by id may match a token element; any other by its text
    if (tok_top && p_->has_token_top(set_, int32_t(id), endp)) {
      out->push_back(int32_t(id));
      continue;
    }
    if (p_->is_opaque(int32_t(id))) continue;
    uint32_t cur = set_;
    bool ok = true;
    for (size_t k = 0; k < nc && ok; ++k) {
      cur = step(cur, c[k]);
      ok = !p_->set(cur).empty();
    }
    if (ok && p_->ends_here(cur, endp)) out->push_back(int32_t(id));
  }
  if (glog) std::fprintf(stderr, "grammar: cold allowed set of %zu tokens in %.1f ms\n", out->size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pass_t0).count());
  p_->cached_ids += out->size();
  if (p_->cached_ids > (64u << 20)) {
    p_->allowed_cache.clear();
    p_->cached_ids = out->size();
  }
  allowed_ = out;
  p_->allowed_cache.emplace(std::move(key), allowed_);
  return *allowed_;
}

bool Qwen4ToolGrammar::advance(int32_t id) {
  if (ended_ || id < 0 || size_t(id) >= v_->n) return false;
  if (v_->is_eog[size_t(id)]) {
    if (!can_end()) return false;
    ended_ = true;
    return true;
  }
  if (v_->dead[size_t(id)]) return false;
  std::lock_guard<std::mutex> lock(p_->mu);
  std::vector<uint32_t> cps;
  const Pu endp = pu_.n_remain == 0 ? v_->end_pu[size_t(id)] : decode(v_->piece[size_t(id)], pu_, cps);
  if (endp.n_remain < 0) return false;
  const uint32_t* c = pu_.n_remain == 0 ? v_->cp_pool.data() + v_->cp_off[size_t(id)] : cps.data();
  const size_t nc = pu_.n_remain == 0 ? v_->cp_off[size_t(id) + 1] - v_->cp_off[size_t(id)] : cps.size();
  // the stacks that take it by id, and (a token no rule names) the stacks that take its text
  std::vector<uint32_t> parts;
  parts.push_back(p_->step_token(set_, id));
  if (!p_->is_opaque(id)) {
    uint32_t cur = set_;
    for (size_t k = 0; k < nc && !p_->set(cur).empty(); ++k) cur = p_->step_cp(cur, c[k]);
    parts.push_back(cur);
  }
  std::vector<Qwen4GrammarProgram::Stack> merged;
  for (uint32_t s : parts)
    for (const auto& st : p_->set(s))
      if (std::find(merged.begin(), merged.end(), st) == merged.end()) merged.push_back(st);
  if (merged.empty()) return false;
  set_ = p_->intern(std::move(merged));
  pu_ = endp;
  allowed_.reset();
  return true;
}

bool Qwen4ToolGrammar::accept(int32_t id) {
  // allowed first: accept() is only for tokens the mask let through
  if (ended_) return false;
  if (!std::binary_search(allowed().begin(), allowed().end(), id)) return false;
  return advance(id);
}

}  // namespace eklow::serve
