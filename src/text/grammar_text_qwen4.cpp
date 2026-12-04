#include "text/grammar_text_qwen4.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "text/chat.hpp"
#include "text/pyfmt.hpp"
#include "text/tool_schema_qwen4.hpp"

namespace eklow::text {

namespace {

using json::Value;
using peg::Id;
using peg::Symbol;
using peg::Trie;

constexpr int kRecursiveLimit = 128;

[[noreturn]] void bad_arg(const std::string& what) { throw ChatError(what); }

std::string join(const std::vector<std::string>& v, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += sep;
    out += v[i];
  }
  return out;
}

std::string repeat(const std::string& s, size_t n) {
  std::string out;
  for (size_t i = 0; i < n; ++i) out += s;
  return out;
}

std::string cpt_to_utf8(uint32_t c) {
  std::string r;
  if (c <= 0x7f) {
    r.push_back(char(c));
  } else if (c <= 0x7ff) {
    r.push_back(char(0xc0 | ((c >> 6) & 0x1f)));
    r.push_back(char(0x80 | (c & 0x3f)));
  } else if (c <= 0xffff) {
    r.push_back(char(0xe0 | ((c >> 12) & 0x0f)));
    r.push_back(char(0x80 | ((c >> 6) & 0x3f)));
    r.push_back(char(0x80 | (c & 0x3f)));
  } else if (c <= 0x10ffff) {
    r.push_back(char(0xf0 | ((c >> 18) & 0x07)));
    r.push_back(char(0x80 | ((c >> 12) & 0x3f)));
    r.push_back(char(0x80 | ((c >> 6) & 0x3f)));
    r.push_back(char(0x80 | (c & 0x3f)));
  } else {
    throw std::invalid_argument("invalid codepoint");
  }
  return r;
}

// ---- common/json-schema-to-grammar.cpp ---------------------------------------------------------------------------------------

std::string build_repetition(const std::string& item, int min_items, int max_items, const std::string& separator = "") {
  if (min_items > max_items) max_items = min_items;
  const bool has_max = max_items != std::numeric_limits<int>::max();
  if (max_items == 0) return "";
  if (min_items == 0 && max_items == 1) return item + "?";
  if (separator.empty()) {
    if (min_items == 1 && !has_max) return item + "+";
    if (min_items == 0 && !has_max) return item + "*";
    return item + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
  }
  auto result = item + " " + build_repetition("(" + separator + " " + item + ")", min_items == 0 ? 0 : min_items - 1, has_max ? max_items - 1 : max_items);
  if (min_items == 0) result = "(" + result + ")?";
  return result;
}

int64_t neg(int64_t v) { return int64_t(0 - uint64_t(v)); }  // the wrap the C++ negation of INT64_MIN gives on x86

void build_min_max_int(int64_t min_value, int64_t max_value, std::stringstream& out, int decimals_left = 16, bool top_level = true) {
  const bool has_min = min_value != std::numeric_limits<int64_t>::min();
  const bool has_max = max_value != std::numeric_limits<int64_t>::max();

  auto digit_range = [&](char from, char to) {
    out << "[";
    if (from == to) out << from;
    else out << from << "-" << to;
    out << "]";
  };
  auto more_digits = [&](int min_digits, int max_digits) {
    out << "[0-9]";
    if (min_digits == max_digits && min_digits == 1) return;
    out << "{";
    out << min_digits;
    if (max_digits != min_digits) {
      out << ",";
      if (max_digits != std::numeric_limits<int>::max()) out << max_digits;
    }
    out << "}";
  };
  std::function<void(const std::string_view&, const std::string_view&)> uniform_range = [&](const std::string_view& from, const std::string_view& to) {
    size_t i = 0;
    while (i < from.length() && i < to.length() && from[i] == to[i]) ++i;
    if (i > 0) out << "\"" << from.substr(0, i) << "\"";
    if (i < from.length() && i < to.length()) {
      if (i > 0) out << " ";
      auto sub_len = from.length() - i - 1;
      if (sub_len > 0) {
        auto from_sub = from.substr(i + 1);
        auto to_sub = to.substr(i + 1);
        auto sub_zeros = repeat("0", sub_len);
        auto sub_nines = repeat("9", sub_len);
        bool to_reached = false;
        out << "(";
        if (from_sub == sub_zeros) {
          digit_range(from[i], char(to[i] - 1));
          out << " ";
          more_digits(int(sub_len), int(sub_len));
        } else {
          out << "[" << from[i] << "] ";
          out << "(";
          uniform_range(from_sub, sub_nines);
          out << ")";
          if (from[i] < to[i] - 1) {
            out << " | ";
            if (to_sub == sub_nines) {
              digit_range(char(from[i] + 1), to[i]);
              to_reached = true;
            } else {
              digit_range(char(from[i] + 1), char(to[i] - 1));
            }
            out << " ";
            more_digits(int(sub_len), int(sub_len));
          }
        }
        if (!to_reached) {
          out << " | ";
          digit_range(to[i], to[i]);
          out << " ";
          uniform_range(sub_zeros, to_sub);
        }
        out << ")";
      } else {
        out << "[" << from[i] << "-" << to[i] << "]";
      }
    }
  };

  if (has_min && has_max) {
    if (min_value < 0 && max_value < 0) {
      out << "\"-\" (";
      build_min_max_int(neg(max_value), neg(min_value), out, decimals_left, true);
      out << ")";
      return;
    }
    if (min_value < 0) {
      out << "\"-\" (";
      build_min_max_int(0, neg(min_value), out, decimals_left, true);
      out << ") | ";
      min_value = 0;
    }
    auto min_s = std::to_string(min_value);
    auto max_s = std::to_string(max_value);
    auto min_digits = min_s.length();
    auto max_digits = max_s.length();
    for (auto digits = min_digits; digits < max_digits; ++digits) {
      uniform_range(min_s, repeat("9", digits));
      min_s = "1" + repeat("0", digits);
      out << " | ";
    }
    uniform_range(min_s, max_s);
    return;
  }

  const int less_decimals = std::max(decimals_left - 1, 1);

  if (has_min) {
    if (min_value < 0) {
      out << "\"-\" (";
      build_min_max_int(std::numeric_limits<int64_t>::min(), neg(min_value), out, decimals_left, false);
      out << ") | [0] | [1-9] ";
      more_digits(0, decimals_left - 1);
    } else if (min_value == 0) {
      if (top_level) {
        out << "[0] | [1-9] ";
        more_digits(0, less_decimals);
      } else {
        more_digits(1, decimals_left);
      }
    } else if (min_value <= 9) {
      char c = char('0' + min_value);
      auto range_start = top_level ? '1' : '0';
      if (c > range_start) {
        digit_range(range_start, char(c - 1));
        out << " ";
        more_digits(1, less_decimals);
        out << " | ";
      }
      digit_range(c, '9');
      out << " ";
      more_digits(0, less_decimals);
    } else {
      auto min_s = std::to_string(min_value);
      auto len = min_s.length();
      auto c = min_s[0];
      if (c > '1') {
        digit_range(top_level ? '1' : '0', char(c - 1));
        out << " ";
        more_digits(int(len), less_decimals);
        out << " | ";
      }
      digit_range(c, c);
      out << " (";
      build_min_max_int(std::stoll(min_s.substr(1)), std::numeric_limits<int64_t>::max(), out, less_decimals, false);
      out << ")";
      if (c < '9') {
        out << " | ";
        digit_range(char(c + 1), '9');
        out << " ";
        more_digits(int(len) - 1, less_decimals);
      }
    }
    return;
  }

  if (has_max) {
    if (max_value >= 0) {
      if (top_level) {
        out << "\"-\" [1-9] ";
        more_digits(0, less_decimals);
        out << " | ";
      }
      build_min_max_int(0, max_value, out, decimals_left, true);
    } else {
      out << "\"-\" (";
      build_min_max_int(neg(max_value), std::numeric_limits<int64_t>::max(), out, decimals_left, false);
      out << ")";
    }
    return;
  }
  throw ChatError("At least one of min_value or max_value must be set");
}

const std::string kSpaceRule = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
  std::string content;
  std::vector<std::string> deps;
};

const std::unordered_map<std::string, BuiltinRule>& primitive_rules() {
  static const std::unordered_map<std::string, BuiltinRule> r = {
      {"boolean", {"(\"true\" | \"false\")", {}}},
      {"decimal-part", {"[0-9]{1,16}", {}}},
      {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
      {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part"}}},
      {"integer", {"(\"-\"? integral-part)", {"integral-part"}}},
      {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
      {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value"}}},
      {"array", {"\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}}},
      {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {}}},
      {"char", {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
      {"string", {"\"\\\"\" char* \"\\\"\"", {"char"}}},
      {"null", {"\"null\"", {}}},
  };
  return r;
}

const std::unordered_map<std::string, BuiltinRule>& string_format_rules() {
  static const std::unordered_map<std::string, BuiltinRule> r = {
      {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
      {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
      {"date-time", {"date \"T\" time", {"date", "time"}}},
      {"date-string", {"\"\\\"\" date \"\\\"\"", {"date"}}},
      {"time-string", {"\"\\\"\" time \"\\\"\"", {"time"}}},
      {"date-time-string", {"\"\\\"\" date-time \"\\\"\"", {"date-time"}}},
  };
  return r;
}

bool is_reserved_name(const std::string& name) {
  static const std::unordered_set<std::string> reserved = [] {
    std::unordered_set<std::string> s;
    s.insert("root");
    for (const auto& p : primitive_rules()) s.insert(p.first);
    for (const auto& p : string_format_rules()) s.insert(p.first);
    return s;
  }();
  return reserved.count(name) != 0;
}

// the escapes of a literal: carriage return, newline, quote and backslash
std::string format_literal(const std::string& literal) {
  std::string out = "\"";
  for (char c : literal) {
    switch (c) {
      case '\r': out += "\\r"; break;
      case '\n': out += "\\n"; break;
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      default: out += c;
    }
  }
  return out + "\"";
}

const std::unordered_set<char> kNonLiteral = {'|', '.', '(', ')', '[', ']', '{', '}', '*', '+', '?', '^', '$'};
const std::unordered_set<char> kEscapedInRegexpsButNotInLiterals = {'^', '$', '.', '[', ']', '(', ')', '|', '{', '}', '*', '+', '?'};

size_t gbnf_escape_length(const std::string& pattern, size_t pos) {
  if (pos + 1 >= pattern.length() || pattern[pos] != '\\') return 0;
  size_t n_hex = 0;
  switch (pattern[pos + 1]) {
    case 'x': n_hex = 2; break;
    case 'u': n_hex = 4; break;
    case 'U': n_hex = 8; break;
    case 't': case 'r': case 'n': case '\\': case '"': case '[': case ']': case '-': return 2;
    default: return 0;
  }
  if (pos + 2 + n_hex > pattern.length()) return 0;
  for (size_t i = pos + 2; i < pos + 2 + n_hex; ++i) {
    const char h = pattern[i];
    if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
  }
  return 2 + n_hex;
}

// nlohmann's dump_float: the shortest digits, positional for 1e-4 <= |x| < 1e15 (the exponent n in 0.d1d2... x 10^n between -3 and
// 15), otherwise d.ddde+XX with at least two digits of exponent
std::string nlohmann_float(double d) {
  if (std::isnan(d)) return "null";
  if (std::isinf(d)) return "null";
  if (d == 0) return std::signbit(d) ? "-0.0" : "0.0";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  std::string sign;
  if (sci[0] == '-') {
    sign = "-";
    sci.erase(0, 1);
  }
  const size_t e = sci.find('e');
  std::string digits = sci.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int exp10 = std::stoi(sci.substr(e + 1));
  const int k = int(digits.size());
  const int decimal_exponent = exp10 - (k - 1);  // value = digits x 10^decimal_exponent
  const int n = k + decimal_exponent;
  std::string out;
  if (k <= n && n <= 15) {
    out = digits + std::string(size_t(n - k), '0') + ".0";
  } else if (0 < n && n <= 15) {
    out = digits.substr(0, size_t(n)) + "." + digits.substr(size_t(n));
  } else if (-4 < n && n <= 0) {
    out = "0." + std::string(size_t(-n), '0') + digits;
  } else {
    const int e10 = n - 1;
    out = digits.substr(0, 1);
    if (k > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", e10 < 0 ? '-' : '+', e10 < 0 ? -e10 : e10);
    out += eb;
  }
  return sign + out;
}

// nlohmann's dump of a JSON value: compact, floats as shortest round-trip
void dump_json(std::string& o, const Value& v) {
  switch (v.kind()) {
    case Value::Kind::Null: o += "null"; break;
    case Value::Kind::Bool: o += v.as_bool() ? "true" : "false"; break;
    case Value::Kind::Int: o += v.int_digits(); break;
    case Value::Kind::Float: o += nlohmann_float(v.as_double()); break;
    case Value::Kind::String: {
      o += '"';
      for (char c : v.as_string()) {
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
      break;
    }
    case Value::Kind::Array: {
      o += '[';
      bool first = true;
      for (const auto& x : v.items()) {
        if (!first) o += ',';
        first = false;
        dump_json(o, x);
      }
      o += ']';
      break;
    }
    case Value::Kind::Object: {
      o += '{';
      bool first = true;
      for (const auto& [k, x] : v.members()) {
        if (!first) o += ',';
        first = false;
        dump_json(o, Value::string(k));
        o += ':';
        dump_json(o, x);
      }
      o += '}';
      break;
    }
  }
}
std::string dump_text(const Value& v) {
  std::string o;
  dump_json(o, v);
  return o;
}

struct UnsupportedPattern : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct InvalidPattern : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Converter {
 public:
  explicit Converter(bool dotall) : dotall_(dotall) { rules_["space"] = kSpaceRule; }

  std::string add_rule(const std::string& name, const std::string& rule) {
    const std::string esc = peg::format_rule_name(name);
    if (rules_.find(esc) == rules_.end() || rules_[esc] == rule) {
      rules_[esc] = rule;
      return esc;
    }
    int i = 0;
    while (rules_.find(esc + std::to_string(i)) != rules_.end() && rules_[esc + std::to_string(i)] != rule) ++i;
    const std::string key = esc + std::to_string(i);
    rules_[key] = rule;
    return key;
  }

  std::string add_schema(const std::string& name, const SchemaNode& schema) { return visit(schema, name); }

  void check_errors() {
    if (!errors_.empty()) throw ChatError("JSON schema conversion failed:\n" + join(errors_, "\n"));
  }

  std::string format_grammar() const {
    std::string out;
    for (const auto& kv : rules_) out += kv.first + " ::= " + kv.second + "\n";
    return out;
  }

 private:
  bool dotall_;
  std::map<std::string, std::string> rules_;
  std::unordered_set<std::string> refs_being_resolved_;
  std::vector<std::string> errors_, warnings_;
  int depth_ = 0;

  struct Guard {
    int& d;
    explicit Guard(int& depth) : d(depth) {
      if (++d > kRecursiveLimit) throw ChatError("JSON schema is nested more than 128 levels deep");
    }
    ~Guard() { --d; }
  };

  std::string add_primitive(const std::string& name, const BuiltinRule& rule) {
    auto n = add_rule(name, rule.content);
    for (const auto& dep : rule.deps) {
      auto it = primitive_rules().find(dep);
      if (it == primitive_rules().end()) {
        it = string_format_rules().find(dep);
        if (it == string_format_rules().end()) {
          errors_.push_back("Rule " + dep + " not known");
          continue;
        }
      }
      if (rules_.find(dep) == rules_.end()) add_primitive(dep, it->second);
    }
    return n;
  }

  std::string generate_union_rule(const std::string& name, const std::vector<std::unique_ptr<SchemaNode>>& alts) {
    std::vector<std::string> rules;
    for (size_t i = 0; i < alts.size(); ++i) rules.push_back(visit(*alts[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i)));
    return join(rules, " | ");
  }

  std::string visit_pattern(const std::string& pattern, const std::string& name) {
    auto snapshot = rules_;
    try {
      return pattern_to_rule(pattern, name);
    } catch (const UnsupportedPattern& e) {
      rules_ = std::move(snapshot);
      warnings_.push_back("pattern " + pattern + " is not supported (" + e.what() + "), accepting any string");
      return add_rule(name, add_primitive("string", primitive_rules().at("string")));
    } catch (const InvalidPattern& e) {
      rules_ = std::move(snapshot);
      errors_.push_back(std::string("Invalid pattern ") + pattern + ": " + e.what());
      return "";
    }
  }

  std::string pattern_to_rule(const std::string& pattern, const std::string& name) {
    if (pattern.length() < 2 || pattern.front() != '^' || pattern.back() != '$') throw UnsupportedPattern("not anchored with '^' and '$'");
    const std::string sub_pattern = pattern.substr(1, pattern.length() - 2);
    std::unordered_map<std::string, std::string> sub_rule_ids;
    size_t i = 0;
    const size_t length = sub_pattern.length();
    int paren_depth = 0;

    using LiteralOrRule = std::pair<std::string, bool>;
    auto to_rule = [&](const LiteralOrRule& ls) { return ls.second ? "\"" + ls.first + "\"" : ls.first; };
    std::function<LiteralOrRule()> transform = [&]() -> LiteralOrRule {
      std::vector<LiteralOrRule> seq;
      auto get_dot = [&]() {
        std::string rule = dotall_ ? "[\\U00000000-\\U0010FFFF]" : "[^\\x0A\\x0D]";
        return add_rule("dot", rule);
      };
      auto join_seq = [&]() {
        std::vector<LiteralOrRule> ret;
        std::string literal;
        auto flush_literal = [&]() {
          if (literal.empty()) return false;
          ret.emplace_back(literal, true);
          literal.clear();
          return true;
        };
        for (const auto& item : seq) {
          if (item.second) {
            literal += item.first;
          } else {
            flush_literal();
            ret.push_back(item);
          }
        }
        flush_literal();
        std::vector<std::string> results;
        for (const auto& item : ret) results.push_back(to_rule(item));
        return std::make_pair(join(results, " "), false);
      };
      while (i < length) {
        const char c = sub_pattern[i];
        if (c == '.') {
          seq.emplace_back(get_dot(), false);
          ++i;
        } else if (c == '(') {
          ++i;
          if (i < length && sub_pattern[i] == '?') {
            if (i + 1 < length && sub_pattern[i + 1] == ':') i += 2;
            else throw UnsupportedPattern("unsupported group syntax");
          }
          ++paren_depth;
          if (paren_depth > kRecursiveLimit) throw UnsupportedPattern("pattern nesting too deep");
          seq.emplace_back("(" + to_rule(transform()) + ")", false);
        } else if (c == ')') {
          ++i;
          if (paren_depth == 0) throw InvalidPattern("unbalanced parentheses");
          --paren_depth;
          return join_seq();
        } else if (c == '^' || c == '$') {
          throw UnsupportedPattern("anchor inside the pattern");
        } else if (c == '[') {
          std::string sq(1, c);
          ++i;
          while (i < length && sub_pattern[i] != ']') {
            if (sub_pattern[i] == '\\') {
              const size_t el = gbnf_escape_length(sub_pattern, i);
              if (el == 0) throw UnsupportedPattern("unsupported escape in character class: " + sub_pattern.substr(i, 2));
              sq += sub_pattern.substr(i, el);
              i += el;
            } else {
              sq += sub_pattern[i];
              ++i;
            }
          }
          if (i >= length) throw InvalidPattern("unterminated character class");
          sq += ']';
          ++i;
          seq.emplace_back(sq, false);
        } else if (c == '|') {
          seq.emplace_back("|", false);
          ++i;
        } else if (c == '*' || c == '+' || c == '?') {
          if (seq.empty()) throw InvalidPattern("nothing to repeat");
          seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
          ++i;
        } else if (c == '{') {
          std::string cb(1, c);
          ++i;
          while (i < length && sub_pattern[i] != '}') {
            cb += sub_pattern[i];
            ++i;
          }
          if (i >= length) throw UnsupportedPattern("unterminated curly brackets");
          cb += '}';
          ++i;
          std::vector<std::string> nums;
          {
            const std::string inner = cb.substr(1, cb.length() - 2);
            size_t start = 0, end = inner.find(',');
            while (end != std::string::npos) {
              nums.push_back(inner.substr(start, end - start));
              start = end + 1;
              end = inner.find(',', start);
            }
            nums.push_back(inner.substr(start));
          }
          int min_times = 0, max_times = std::numeric_limits<int>::max();
          if (nums.size() != 1 && nums.size() != 2) throw UnsupportedPattern("wrong number of values in curly brackets");
          try {
            if (nums.size() == 1) {
              min_times = max_times = std::stoi(nums[0]);
            } else {
              if (!nums[0].empty()) min_times = std::stoi(nums[0]);
              if (!nums[1].empty()) max_times = std::stoi(nums[1]);
            }
          } catch (const std::logic_error&) {
            throw UnsupportedPattern("invalid number in curly brackets");
          }
          if (seq.empty()) throw InvalidPattern("nothing to repeat");
          auto& last = seq.back();
          auto& sub = last.first;
          const bool sub_is_literal = last.second;
          if (!sub_is_literal) {
            std::string& sub_id = sub_rule_ids[sub];
            if (sub_id.empty()) sub_id = add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
            sub = sub_id;
          }
          seq.back().first = build_repetition(sub_is_literal ? "\"" + sub + "\"" : sub, min_times, max_times, "");
          seq.back().second = false;
        } else {
          std::string literal;
          auto is_non_literal = [&](char ch) { return kNonLiteral.count(ch) != 0; };
          while (i < length) {
            if (sub_pattern[i] == '\\') {
              if (i == length - 1) throw InvalidPattern("trailing backslash");
              const char next = sub_pattern[i + 1];
              if (kEscapedInRegexpsButNotInLiterals.count(next)) {
                ++i;
                literal += sub_pattern[i];
                ++i;
              } else {
                const size_t el = gbnf_escape_length(sub_pattern, i);
                if (el == 0) throw UnsupportedPattern("unsupported escape: " + sub_pattern.substr(i, 2));
                literal += sub_pattern.substr(i, el);
                i += el;
              }
            } else if (sub_pattern[i] == '"') {
              literal += "\\\"";
              ++i;
            } else if (!is_non_literal(sub_pattern[i]) &&
                       (i == length - 1 || literal.empty() || sub_pattern[i + 1] == '.' || !is_non_literal(sub_pattern[i + 1]))) {
              literal += sub_pattern[i];
              ++i;
            } else {
              break;
            }
          }
          if (literal.empty()) throw UnsupportedPattern(std::string("unsupported character: ") + c);
          seq.emplace_back(literal, true);
        }
      }
      return join_seq();
    };
    const auto rule = to_rule(transform());
    if (paren_depth != 0) throw InvalidPattern("unbalanced parentheses");
    return add_rule(name, "\"\\\"\" (" + rule + ") \"\\\"\"");
  }

  std::string not_strings(const std::vector<std::string>& strings) {
    Trie trie;
    int32_t n_patterns = 0;
    for (const auto& w : strings) {
      size_t cur = 0, pos = 0;
      while (pos < w.size()) {
        auto r = peg::parse_utf8(w, pos);
        if (r.status != peg::Utf8::Success) break;
        cur = trie.extend(cur, Symbol::cp(r.codepoint));
        pos += r.bytes;
      }
      if (trie.mark(cur, n_patterns) == n_patterns) ++n_patterns;
    }
    const std::string char_rule = add_primitive("char", primitive_rules().at("char"));
    std::ostringstream out;
    out << "[\"] ( ";
    std::function<void(size_t, int)> visit_node = [&](size_t idx, int depth) {
      if (depth >= kRecursiveLimit) throw ChatError("JSON schema property name is longer than 128 chars");
      const auto& node = trie.nodes[idx];
      std::string rejects;
      bool first = true;
      for (const auto& [sym, child] : node.children) {
        const std::string c = cpt_to_utf8(sym.value);
        rejects += c;
        if (first) first = false;
        else out << " | ";
        out << "[" << c << "]";
        if (!trie.nodes[child].children.empty()) {
          out << " (";
          visit_node(child, depth + 1);
          out << ")";
        } else {
          out << " " << char_rule << "+";
        }
      }
      if (!node.children.empty()) out << " | [^\"" << rejects << "] " << char_rule << "*";
    };
    visit_node(0, 0);
    out << " )";
    if (trie.nodes[0].pattern < 0) out << "?";
    out << " [\"]";
    return out.str();
  }

  std::string resolve_ref(const SchemaNode& schema) {
    auto it = schema.ref.find('#');
    const std::string fragment = it != std::string::npos ? schema.ref.substr(it + 1) : schema.ref;
    std::string ref_name = "ref" + peg::format_rule_name(fragment);
    if (rules_.find(ref_name) == rules_.end() && refs_being_resolved_.find(schema.ref) == refs_being_resolved_.end()) {
      if (!schema.target) {
        errors_.push_back("Unresolved $ref " + schema.ref);
        return "";
      }
      refs_being_resolved_.insert(schema.ref);
      ref_name = visit(*schema.target, ref_name);
      refs_being_resolved_.erase(schema.ref);
    }
    return ref_name;
  }

  std::string build_object_rule(const std::vector<std::pair<std::string, const SchemaNode*>>& properties,
                                const std::unordered_set<std::string>& required, const std::string& name,
                                const SchemaNode* additional_properties) {
    std::vector<std::string> required_props, optional_props, prop_names;
    std::unordered_map<std::string, std::string> prop_kv_rule_names;
    for (const auto& kv : properties) {
      const auto& prop_name = kv.first;
      const std::string prop_rule_name = visit(*kv.second, name + (name.empty() ? "" : "-") + prop_name);
      prop_kv_rule_names[prop_name] = add_rule(name + (name.empty() ? "" : "-") + prop_name + "-kv",
                                               format_literal(dump_text(Value::string(prop_name))) + " space \":\" space " + prop_rule_name);
      if (required.find(prop_name) != required.end()) required_props.push_back(prop_name);
      else optional_props.push_back(prop_name);
      prop_names.push_back(prop_name);
    }
    if (additional_properties) {
      const std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
      const std::string value_rule = additional_properties->kind != SchemaNode::Any ? visit(*additional_properties, sub_name + "-value")
                                                                                    : add_primitive("value", primitive_rules().at("value"));
      const auto key_rule = prop_names.empty() ? add_primitive("string", primitive_rules().at("string")) : add_rule(sub_name + "-k", not_strings(prop_names));
      const std::string kv_rule = add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
      prop_kv_rule_names["*"] = kv_rule;
      optional_props.push_back("*");
    }
    if (required_props.empty() && optional_props.empty()) return "\"{\" space \"}\"";

    std::string rule = "\"{\" space ";
    for (size_t i = 0; i < required_props.size(); ++i) {
      if (i > 0) rule += " \",\" space ";
      rule += prop_kv_rule_names[required_props[i]];
    }
    if (!optional_props.empty()) {
      rule += " (";
      if (!required_props.empty()) rule += " \",\" space ( ";
      std::function<std::string(const std::vector<std::string>&, bool)> get_recursive_refs = [&](const std::vector<std::string>& ks, bool first_is_optional) {
        std::string res;
        if (ks.empty()) return res;
        const std::string& k = ks[0];
        const std::string kv_rule_name = prop_kv_rule_names[k];
        const std::string comma_ref = "( \",\" space " + kv_rule_name + " )";
        if (first_is_optional) res = comma_ref + (k == "*" ? "*" : "?");
        else res = kv_rule_name + (k == "*" ? " " + comma_ref + "*" : "");
        if (ks.size() > 1) {
          res += " " + add_rule(name + (name.empty() ? "" : "-") + k + "-rest",
                                get_recursive_refs(std::vector<std::string>(ks.begin() + 1, ks.end()), true));
        }
        return res;
      };
      for (size_t i = 0; i < optional_props.size(); ++i) {
        if (i > 0) rule += " | ";
        rule += get_recursive_refs(std::vector<std::string>(optional_props.begin() + long(i), optional_props.end()), false);
      }
      if (!required_props.empty()) rule += " )";
      rule += " )?";
    }
    rule += " space \"}\"";
    return rule;
  }

  static std::string generate_constant_rule(const Value& value) { return format_literal(dump_text(value)); }

  std::string visit_primitive(const std::string& rule_name, const std::string& type) {
    return add_primitive(rule_name == "root" ? "root" : type, primitive_rules().at(type));
  }

  std::string visit_all_of(const SchemaNode& schema, const std::string& name, const std::string& rule_name) {
    std::unordered_set<std::string> required;
    std::vector<std::pair<std::string, const SchemaNode*>> properties;
    std::map<std::string, size_t> enum_values;
    std::vector<const SchemaNode*> leaves;
    std::function<void(const SchemaNode&, bool, int)> add_component = [&](const SchemaNode& comp, bool is_required, int depth) {
      if (depth >= kRecursiveLimit) throw ChatError("JSON schema is nested more than 128 levels deep");
      if (comp.kind == SchemaNode::Ref) {
        if (comp.target) add_component(*comp.target, is_required, depth + 1);
      } else if (comp.kind == SchemaNode::Object) {
        for (const auto& prop : comp.properties) {
          properties.emplace_back(prop.name, prop.schema.get());
          if (is_required) required.insert(prop.name);
        }
      } else if (comp.kind == SchemaNode::Enum) {
        for (const auto& v : comp.values) enum_values[generate_constant_rule(v)] += 1;
      } else if (is_required && comp.kind != SchemaNode::Any) {
        leaves.push_back(&comp);
      }
    };
    for (const auto& child : schema.children) {
      if (child->kind == SchemaNode::AnyOf) {
        for (const auto& alt : child->children) add_component(*alt, false, 0);
      } else {
        add_component(*child, true, 0);
      }
    }
    if (!enum_values.empty()) {
      std::vector<std::string> intersection;
      for (const auto& p : enum_values)
        if (p.second == schema.children.size()) intersection.push_back(p.first);
      if (!intersection.empty()) return add_rule(rule_name, "(" + join(intersection, " | ") + ")");
    }
    if (properties.empty() && !leaves.empty()) {
      if (leaves.size() == 1) return visit(*leaves[0], name);
      bool all_numeric = true, any_integer = false;
      int64_t lo = std::numeric_limits<int64_t>::min(), hi = std::numeric_limits<int64_t>::max();
      for (const auto* leaf : leaves) {
        if (leaf->kind == SchemaNode::Integer) {
          any_integer = true;
          lo = std::max(lo, leaf->minimum);
          hi = std::min(hi, leaf->maximum);
        } else if (leaf->kind != SchemaNode::Number) {
          all_numeric = false;
        }
      }
      if (all_numeric) {
        if (lo > hi) throw ChatError("allOf has an empty numeric range");
        if (any_integer) {
          SchemaNode merged;
          merged.kind = SchemaNode::Integer;
          merged.minimum = lo;
          merged.maximum = hi;
          return visit(merged, name);
        }
        return visit(*leaves[0], name);
      }
    }
    return add_rule(rule_name, build_object_rule(properties, required, name, nullptr));
  }

  std::string visit(const SchemaNode& schema, const std::string& name) {
    Guard guard(depth_);
    const std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;
    const std::string sub_name = name + (name.empty() ? "" : "-");
    switch (schema.kind) {
      case SchemaNode::Ref: return add_rule(rule_name, resolve_ref(schema));
      case SchemaNode::AnyOf: return add_rule(rule_name, generate_union_rule(name, schema.children));
      case SchemaNode::AllOf: return visit_all_of(schema, name, rule_name);
      case SchemaNode::Const: return add_rule(rule_name, generate_constant_rule(schema.value));
      case SchemaNode::Enum: {
        std::vector<std::string> vals;
        for (const auto& v : schema.values) vals.push_back(generate_constant_rule(v));
        return add_rule(rule_name, "(" + join(vals, " | ") + ")");
      }
      case SchemaNode::Object: {
        if (schema.properties.empty() && schema.additional && schema.additional->kind == SchemaNode::Any)
          return add_rule(rule_name, add_primitive("object", primitive_rules().at("object")));
        std::vector<std::pair<std::string, const SchemaNode*>> properties;
        std::unordered_set<std::string> required;
        for (const auto& prop : schema.properties) {
          properties.emplace_back(prop.name, prop.schema.get());
          if (prop.required) required.insert(prop.name);
        }
        return add_rule(rule_name, build_object_rule(properties, required, name, schema.additional.get()));
      }
      case SchemaNode::Tuple: {
        std::string rule = "\"[\" space ";
        for (size_t i = 0; i < schema.children.size(); ++i) {
          if (i > 0) rule += " \",\" space ";
          rule += visit(*schema.children[i], sub_name + "tuple-" + std::to_string(i));
        }
        rule += " space \"]\"";
        return add_rule(rule_name, rule);
      }
      case SchemaNode::Array: {
        if (schema.items->kind == SchemaNode::Any && schema.min_items == 0 && schema.max_items < 0) return visit_primitive(rule_name, "array");
        const std::string item_rule_name = visit(*schema.items, sub_name + "item");
        const int max_items = schema.max_items < 0 ? std::numeric_limits<int>::max() : schema.max_items;
        return add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, schema.min_items, max_items, "\",\" space") + " space \"]\"");
      }
      case SchemaNode::String: {
        if (!schema.pattern.empty()) return visit_pattern(schema.pattern, rule_name);
        if (schema.format == SchemaNode::FUuid) return visit_primitive(rule_name, "uuid");
        if (schema.format != SchemaNode::FNone) {
          const std::string prim = std::string(schema.format == SchemaNode::FDate ? "date" : schema.format == SchemaNode::FTime ? "time" : "date-time") + "-string";
          return add_rule(rule_name, add_primitive(prim, string_format_rules().at(prim)));
        }
        if (schema.min_length > 0 || schema.max_length >= 0) {
          const std::string char_rule = add_primitive("char", primitive_rules().at("char"));
          const int max_len = schema.max_length < 0 ? std::numeric_limits<int>::max() : schema.max_length;
          return add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, schema.min_length, max_len) + " \"\\\"\"");
        }
        return visit_primitive(rule_name, "string");
      }
      case SchemaNode::Integer: {
        if (schema.minimum == std::numeric_limits<int64_t>::min() && schema.maximum == std::numeric_limits<int64_t>::max()) return visit_primitive(rule_name, "integer");
        std::stringstream out;
        out << "(";
        build_min_max_int(schema.minimum, schema.maximum, out);
        out << ")";
        return add_rule(rule_name, out.str());
      }
      case SchemaNode::Number: return visit_primitive(rule_name, "number");
      case SchemaNode::Boolean: return visit_primitive(rule_name, "boolean");
      case SchemaNode::Null: return visit_primitive(rule_name, "null");
      case SchemaNode::Any: return add_rule(rule_name, add_primitive("value", primitive_rules().at("value")));
    }
    return "";
  }
};

// ---- common/peg-parser.cpp's grammar ---------------------------------------------------------------------------------------------

std::string gbnf_escape_char_class(uint32_t c) {
  if (c == '-' || c == ']' || c == '[' || c == '\\') return "\\" + std::string(1, char(c));
  if (c == '\n') return "\\n";
  if (c == '\t') return "\\t";
  if (c == '\r') return "\\r";
  if (c >= 0x20 && c <= 0x7E) return std::string(1, char(c));
  char buf[16];
  const char* hex = "0123456789ABCDEF";
  if (c <= 0xFF) {
    buf[0] = '\\';
    buf[1] = 'x';
    buf[2] = hex[(c >> 4) & 0xF];
    buf[3] = hex[c & 0xF];
    buf[4] = 0;
  } else if (c <= 0xFFFF) {
    buf[0] = '\\';
    buf[1] = 'u';
    buf[2] = hex[(c >> 12) & 0xF];
    buf[3] = hex[(c >> 8) & 0xF];
    buf[4] = hex[(c >> 4) & 0xF];
    buf[5] = hex[c & 0xF];
    buf[6] = 0;
  } else {
    buf[0] = '\\';
    buf[1] = 'U';
    for (int i = 0; i < 8; ++i) buf[2 + i] = hex[(c >> ((7 - i) * 4)) & 0xF];
    buf[10] = 0;
  }
  return buf;
}

std::string gbnf_char_class(const std::vector<uint32_t>& chars, bool negate) {
  std::string s = negate ? "[^" : "[";
  for (uint32_t ch : chars) s += gbnf_escape_char_class(ch);
  return s + "]";
}

std::string gbnf_token_set(const std::vector<uint32_t>& tokens, bool negate) {
  std::string s = negate ? "!<[" : "<[";
  for (size_t i = 0; i < tokens.size();) {
    size_t j = i;
    while (j + 1 < tokens.size() && tokens[j + 1] == tokens[j] + 1) ++j;
    s += (i == 0 ? "" : ",") + std::to_string(tokens[i]);
    if (j > i) s += "-" + std::to_string(tokens[j]);
    i = j + 1;
  }
  return s + "]>";
}

// common_aho_corasick
struct AhoCorasick {
  Trie t;
  std::vector<size_t> fail, order;
  std::vector<int32_t> match;
  std::set<Symbol> alphabet;

  explicit AhoCorasick(Trie trie) : t(std::move(trie)) {
    const auto& nodes = t.nodes;
    const size_t n = nodes.size();
    fail.assign(n, 0);
    order.reserve(n);
    std::deque<size_t> queue{0};
    while (!queue.empty()) {
      const size_t u = queue.front();
      queue.pop_front();
      order.push_back(u);
      for (const auto& [ch, v] : nodes[u].children) {
        if (u != 0) {
          size_t f = fail[u];
          while (f && nodes[f].children.find(ch) == nodes[f].children.end()) f = fail[f];
          auto it = nodes[f].children.find(ch);
          fail[v] = (it != nodes[f].children.end() && it->second != v) ? it->second : 0;
        }
        queue.push_back(v);
      }
    }
    match.assign(n, -1);
    for (size_t u : order) match[u] = nodes[u].pattern >= 0 ? nodes[u].pattern : (u != 0 ? match[fail[u]] : -1);
    for (const auto& node : nodes)
      for (const auto& [ch, v] : node.children) alphabet.insert(ch);
  }
  size_t num_states() const { return t.nodes.size(); }
  bool is_terminal(size_t s) const { return match[s] >= 0; }
  size_t next(size_t state, Symbol ch) const {
    const auto& nodes = t.nodes;
    while (state && nodes[state].children.find(ch) == nodes[state].children.end()) state = fail[state];
    auto it = nodes[state].children.find(ch);
    return it != nodes[state].children.end() ? it->second : 0;
  }
};

struct AcSymbols {
  std::vector<uint32_t> chars, tokens;
  void add(const Symbol& s) { (s.token ? tokens : chars).push_back(s.value); }
  std::vector<std::string> alternatives(const std::string& next = "") const {
    std::vector<std::string> alts;
    const std::string tail = next.empty() ? "" : " " + next;
    if (!chars.empty()) alts.push_back(gbnf_char_class(chars, false) + tail);
    if (!tokens.empty()) alts.push_back(gbnf_token_set(tokens, false) + tail);
    return alts;
  }
};

using BuildRule = std::function<std::string(const AcSymbols&, const std::map<size_t, AcSymbols>&, const std::map<size_t, AcSymbols>&, const std::string&,
                                            const std::function<std::string(size_t)>&)>;

std::string gbnf_ac_grammar(Converter& builder, const std::string& prefix, const Trie& trie, const std::set<uint32_t>& opaque, const BuildRule& build_rule,
                            AhoCorasick*& ac_out, std::unique_ptr<AhoCorasick>& holder) {
  holder = std::make_unique<AhoCorasick>(trie);
  AhoCorasick& ac = *holder;
  ac_out = &ac;
  bool token_only = true;
  for (const auto& sym : ac.alphabet) token_only = token_only && sym.token;
  auto state_name = [&](size_t s) -> std::string {
    if (s == 0) return prefix;
    std::string num = std::to_string(s);
    num = num.size() == 1 ? ("0" + num) : num;
    return prefix + "-" + num;
  };
  for (size_t q = 0; q < ac.num_states(); ++q) {
    if (ac.is_terminal(q)) continue;
    std::map<size_t, AcSymbols> buckets, completing_to;
    AcSymbols completing, specific;
    for (const auto& sym : ac.alphabet) {
      const size_t d = ac.next(q, sym);
      if (ac.is_terminal(d)) {
        completing.add(sym);
        completing_to[d].add(sym);
        specific.add(sym);
      } else if (d != 0) {
        buckets[d].add(sym);
        specific.add(sym);
      }
    }
    std::string fallback;
    if (token_only) {
      fallback = gbnf_token_set(specific.tokens, true);
    } else {
      fallback = specific.chars.empty() ? "." : gbnf_char_class(specific.chars, true);
      std::vector<uint32_t> others;
      for (uint32_t token : opaque)
        if (std::find(specific.tokens.begin(), specific.tokens.end(), token) == specific.tokens.end()) others.push_back(token);
      if (!others.empty()) fallback = "(" + fallback + " | " + gbnf_token_set(others, false) + ")";
    }
    fallback += " " + state_name(0);
    builder.add_rule(state_name(q), build_rule(completing, completing_to, buckets, fallback, state_name));
  }
  return state_name(0);
}

std::string gbnf_excluding_grammar(Converter& builder, const std::string& prefix, const Trie& trie, const std::set<uint32_t>& opaque) {
  AhoCorasick* ac = nullptr;
  std::unique_ptr<AhoCorasick> holder;
  return gbnf_ac_grammar(
      builder, prefix, trie, opaque,
      [](const AcSymbols&, const std::map<size_t, AcSymbols>&, const std::map<size_t, AcSymbols>& buckets, const std::string& fallback,
         const std::function<std::string(size_t)>& state_name) {
        std::string rhs = "|";
        for (const auto& [d, symbols] : buckets)
          for (const auto& alt : symbols.alternatives(state_name(d))) rhs += " " + alt + " |";
        rhs += " " + fallback;
        return rhs;
      },
      ac, holder);
}

std::string gbnf_including_grammar(Converter& builder, const std::string& prefix, const Trie& trie, const std::set<uint32_t>& opaque,
                                   const std::vector<std::string>& rests, bool optional) {
  AhoCorasick* acp = nullptr;
  std::unique_ptr<AhoCorasick> holder;
  // the automaton is built inside gbnf_ac_grammar; the lambda below reads its failure links through acp
  auto rests_at = [&](size_t s, bool& terminal) {
    std::vector<std::string> alts;
    terminal = false;
    for (; s != 0; s = acp->fail[s]) {
      const auto pattern = acp->t.nodes[s].pattern;
      if (pattern < 0) continue;
      if (rests[pattern].empty()) terminal = true;
      else if (std::find(alts.begin(), alts.end(), rests[pattern]) == alts.end()) alts.push_back(rests[pattern]);
    }
    return alts;
  };
  return gbnf_ac_grammar(
      builder, prefix, trie, opaque,
      [&](const AcSymbols&, const std::map<size_t, AcSymbols>& completing_to, const std::map<size_t, AcSymbols>& buckets, const std::string& fallback,
          const std::function<std::string(size_t)>& state_name) {
        std::vector<std::string> alts;
        AcSymbols terminating;
        for (const auto& [d, symbols] : completing_to) {
          bool terminal = false;
          auto rest = rests_at(d, terminal);
          if (!rest.empty())
            for (auto& alt : symbols.alternatives(rest.size() == 1 ? rest[0] : "(" + join(rest, " | ") + ")")) alts.push_back(std::move(alt));
          if (terminal) {
            terminating.chars.insert(terminating.chars.end(), symbols.chars.begin(), symbols.chars.end());
            terminating.tokens.insert(terminating.tokens.end(), symbols.tokens.begin(), symbols.tokens.end());
          }
        }
        for (auto& alt : terminating.alternatives()) alts.push_back(std::move(alt));
        for (const auto& [d, symbols] : buckets)
          for (auto& alt : symbols.alternatives(state_name(d))) alts.push_back(std::move(alt));
        alts.push_back(fallback);
        return (optional ? "| " : "") + join(alts, " | ");
      },
      acp, holder);
}

struct Reachable {
  std::set<std::string> rules;
  std::set<uint32_t> tokens;
};

void collect_reachable(const peg::Arena& arena, Id root, Reachable& reachable) {
  std::set<std::string> visited;
  std::function<void(Id)> visit = [&](Id id) {
    const peg::Parser& p = arena.get(id);
    switch (p.kind) {
      case peg::K_TOKEN: reachable.tokens.insert(uint32_t(p.token)); break;
      case peg::K_UNTIL:
        if (p.content != peg::kInvalid) visit(p.content);
        for (const auto& b : p.branches) {
          visit(b.delimiter);
          if (b.rest != peg::kInvalid) visit(b.rest);
        }
        break;
      case peg::K_SEQUENCE:
      case peg::K_CHOICE:
        for (Id c : p.children) visit(c);
        break;
      case peg::K_REPEAT:
      case peg::K_AND:
      case peg::K_NOT:
      case peg::K_TAG:
      case peg::K_ATOMIC:
      case peg::K_GBNF:
      case peg::K_SCHEMA: visit(p.child); break;
      case peg::K_RULE:
        if (visited.find(p.text) == visited.end()) {
          visited.insert(p.text);
          reachable.rules.insert(p.text);
          visit(p.child);
        }
        break;
      case peg::K_REF: visit(arena.get_rule(p.text)); break;
      default: break;
    }
  };
  visit(root);
}

// effective_parser: the parser behind tags and atomics (and a schema that delegates, which none here does)
const peg::Parser& effective(const peg::Arena& arena, Id id) {
  while (true) {
    const peg::Parser& p = arena.get(id);
    if (p.kind == peg::K_TAG || p.kind == peg::K_ATOMIC) id = p.child;
    else return p;
  }
}

// insert_delimiter, as peg.cpp's (the trigger starts)
std::set<size_t> insert_delimiter(Trie& trie, const peg::Arena& arena, Id id, std::set<size_t> from = {0}) {
  const peg::Parser& p = arena.get(id);
  switch (p.kind) {
    case peg::K_TAG:
    case peg::K_ATOMIC: return insert_delimiter(trie, arena, p.child, std::move(from));
    case peg::K_LITERAL: {
      std::set<size_t> ends;
      for (size_t node : from) {
        size_t pos = 0;
        while (pos < p.text.size()) {
          const auto r = peg::parse_utf8(p.text, pos);
          if (r.status != peg::Utf8::Success) break;
          node = trie.extend(node, Symbol::cp(r.codepoint));
          pos += r.bytes;
        }
        ends.insert(node);
      }
      return ends;
    }
    case peg::K_TOKEN: {
      std::set<size_t> ends;
      for (size_t node : from) ends.insert(trie.extend(node, Symbol::tok(p.token)));
      return ends;
    }
    case peg::K_CHOICE: {
      std::set<size_t> ends;
      for (Id c : p.children) {
        auto e = insert_delimiter(trie, arena, c, from);
        ends.insert(e.begin(), e.end());
      }
      return ends;
    }
    case peg::K_SEQUENCE:
      for (Id c : p.children) from = insert_delimiter(trie, arena, c, std::move(from));
      return from;
    default: throw std::invalid_argument("a delimiter may only be a sequence of literals, tokens, and choices of them");
  }
}

}  // namespace

std::string build_grammar_text(const peg::Arena& arena, bool lazy) {
  Converter builder(false);
  Reachable reachable;

  std::function<std::string(Id)> to_gbnf = [&](Id id) -> std::string {
    const peg::Parser& p = arena.get(id);
    switch (p.kind) {
      case peg::K_EPS:
      case peg::K_END: return "";
      case peg::K_LITERAL: return format_literal(p.text);
      case peg::K_TOKEN: return "<[" + std::to_string(p.token) + "]>";
      case peg::K_SEQUENCE: {
        std::string s;
        for (Id child : p.children) {
          auto g = to_gbnf(child);
          if (g.empty()) continue;
          if (!s.empty()) s += " ";
          const auto& cp = effective(arena, child);
          if (cp.kind == peg::K_CHOICE || cp.kind == peg::K_SEQUENCE) s += "(" + g + ")";
          else s += g;
        }
        return s;
      }
      case peg::K_CHOICE: {
        std::string s;
        for (Id child : p.children) {
          if (!s.empty()) s += " | ";
          auto g = to_gbnf(child);
          const auto& cp = effective(arena, child);
          if (cp.kind == peg::K_CHOICE) s += "(" + g + ")";
          else s += g;
        }
        return s;
      }
      case peg::K_REPEAT: {
        auto g = to_gbnf(p.child);
        const auto& cp = effective(arena, p.child);
        if (cp.kind == peg::K_CHOICE || cp.kind == peg::K_SEQUENCE) g = "(" + g + ")";
        if (p.min == 0 && p.max == 1) return g + "?";
        if (p.min == 0 && p.max == -1) return g + "*";
        if (p.min == 1 && p.max == -1) return g + "+";
        if (p.max == -1) return g + "{" + std::to_string(p.min) + ",}";
        if (p.min == p.max) {
          if (p.min == 1) return g;
          return g + "{" + std::to_string(p.min) + "}";
        }
        return g + "{" + std::to_string(p.min) + "," + std::to_string(p.max) + "}";
      }
      case peg::K_AND:
      case peg::K_NOT: return "";
      case peg::K_ANY: return ".";
      case peg::K_SPACE: return "space";
      case peg::K_CHARS: {
        std::string r = p.text;
        if (p.min == 0 && p.max == 1) return r + "?";
        if (p.min == 0 && p.max == -1) return r + "*";
        if (p.min == 1 && p.max == -1) return r + "+";
        if (p.max == -1) return r + "{" + std::to_string(p.min) + ",}";
        if (p.min == p.max) {
          if (p.min == 1) return r;
          return r + "{" + std::to_string(p.min) + "}";
        }
        return r + "{" + std::to_string(p.min) + "," + std::to_string(p.max) + "}";
      }
      case peg::K_STRING: {
        const std::string delim(1, p.delimiter);
        return "( [^" + delim + "\\\\] | \"\\\\\" ( [" + delim + "\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{4} ) )*";
      }
      case peg::K_UNTIL: {
        const std::string prefix = "until-" + std::to_string(id);
        if (!p.include) {
          if (p.branches.empty()) return ".*";
          return gbnf_excluding_grammar(builder, prefix, p.matcher, reachable.tokens);
        }
        std::vector<std::string> rests;
        for (size_t b = 0; b < p.branches.size(); ++b) {
          const Id rest = p.branches[b].rest;
          rests.push_back(rest == peg::kInvalid ? "" : builder.add_rule(prefix + "-rest-" + std::to_string(b), to_gbnf(rest)));
        }
        return gbnf_including_grammar(builder, prefix, p.matcher, reachable.tokens, rests, p.optional);
      }
      case peg::K_SCHEMA: return builder.add_schema(p.text, *p.node);
      case peg::K_RULE: return p.text;
      case peg::K_REF: return p.text;
      case peg::K_TAG:
      case peg::K_ATOMIC: return to_gbnf(p.child);
      case peg::K_GBNF: return p.text;
    }
    return "";
  };

  // Trigger rules, sorted by name
  std::vector<const peg::Parser*> trigger_rules;
  for (const auto& [name, id] : arena.rules) {
    const peg::Parser& p = arena.get(id);
    if (p.kind == peg::K_RULE && p.trigger) trigger_rules.push_back(&p);
  }
  std::sort(trigger_rules.begin(), trigger_rules.end(), [](const auto* a, const auto* b) { return a->text < b->text; });
  bool scans = false;
  for (const auto* r : trigger_rules) scans = scans || r->start != peg::kInvalid;
  if (scans)
    for (const auto* r : trigger_rules)
      if (r->start == peg::kInvalid) throw ChatError("trigger rule without a start in a scanning grammar: " + r->text);

  if (lazy && scans) {
    for (const auto* r : trigger_rules) {
      collect_reachable(arena, r->start, reachable);
      collect_reachable(arena, r->rest, reachable);
    }
  } else if (lazy) {
    for (const auto* r : trigger_rules) collect_reachable(arena, arena.rules.at(r->text), reachable);
  } else {
    collect_reachable(arena, arena.root, reachable);
  }

  // rules in the order of the arena's map; the output is sorted by name, so only a name clash could tell them apart
  for (const auto& [name, rule_id] : arena.rules) {
    if (reachable.rules.find(name) == reachable.rules.end()) continue;
    const peg::Parser& p = arena.get(rule_id);
    if (p.kind == peg::K_RULE) builder.add_rule(p.text, to_gbnf(p.child));
  }

  if (lazy && scans) {
    Trie starts;
    std::vector<std::string> rests;
    for (const auto* r : trigger_rules) {
      const auto value = int32_t(rests.size());
      rests.push_back(builder.add_rule(r->text + "-rest", to_gbnf(r->rest)));
      for (size_t end : insert_delimiter(starts, arena, r->start)) {
        const auto owner = starts.mark(end, value);
        if (owner != value) throw ChatError("trigger rules " + trigger_rules[size_t(owner)]->text + " and " + r->text + " must not share a start");
      }
    }
    builder.add_rule("root", gbnf_including_grammar(builder, "trigger", starts, reachable.tokens, rests, true));
  } else if (lazy) {
    std::vector<std::string> names;
    for (const auto* r : trigger_rules) names.push_back(r->text);
    builder.add_rule("root", join(names, " | "));
  } else if (arena.root != peg::kInvalid) {
    builder.add_rule("root", to_gbnf(arena.root));
  }
  builder.check_errors();
  return builder.format_grammar();
}

std::string qwen4_grammar(const peg::Arena& arena, const Qwen4Mode& mode) {
  const bool has_response_format = mode.has_response_format();
  const bool include = has_response_format || mode.use_tools();
  if (!include) return "";
  return build_grammar_text(arena, !has_response_format && mode.tool_choice == Qwen4ToolChoice::Auto);
}

}  // namespace eklow::text
