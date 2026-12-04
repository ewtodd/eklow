#include "text/llama_json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "text/pyfmt.hpp"

namespace eklow::text {

namespace {

using json::Value;

bool fits_int64(const std::string& d) {
  errno = 0;
  std::strtoll(d.c_str(), nullptr, 10);
  return errno == 0;
}

// \b \f \n \r \t, the other controls as \u00xx (lower case), nothing else escaped: json.dumps(ensure_ascii=False).
void quote(std::string& o, const std::string& s) {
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

void dump(std::string& o, const Value& v, bool sort_keys) {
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
      o += '[';
      bool first = true;
      for (const auto& x : v.items()) {
        if (!first) o += ',';
        first = false;
        dump(o, x, sort_keys);
      }
      o += ']';
      break;
    }
    case Value::Kind::Object: {
      std::vector<const Value::Member*> ms;
      for (const auto& m : v.members()) ms.push_back(&m);
      // Python orders by code point, which is the byte order of UTF-8.
      if (sort_keys) std::stable_sort(ms.begin(), ms.end(), [](auto* a, auto* b) { return a->first < b->first; });
      o += '{';
      bool first = true;
      for (const auto* m : ms) {
        if (!first) o += ',';
        first = false;
        quote(o, m->first);
        o += ':';
        dump(o, m->second, sort_keys);
      }
      o += '}';
      break;
    }
  }
}

}  // namespace

std::string jinja_tojson(const Value& v, bool sort_keys) {
  std::string o;
  dump(o, v, sort_keys);
  return o;
}

Value parse_llama_json(std::string_view text) { return llama_json(parse_llama_json_raw(text)); }

Value parse_llama_json_raw(std::string_view text) {
  // nlohmann refuses what eklow's parser repairs: a \u escape of half a surrogate pair.
  bool in_string = false;
  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (!in_string) {
      in_string = c == '"';
      continue;
    }
    if (c == '"') {
      in_string = false;
    } else if (c == '\\' && i + 1 < text.size()) {
      if (text[i + 1] != 'u') {
        ++i;
        continue;
      }
      auto hex4 = [&](size_t at) -> int64_t {
        if (at + 6 > text.size() || text[at] != '\\' || text[at + 1] != 'u') return -1;
        int64_t v = 0;
        for (size_t k = 2; k < 6; ++k) {
          const char h = text[at + k];
          v = v * 16 + (h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -100000);
        }
        return v;
      };
      const int64_t cp = hex4(i);
      if (cp >= 0xD800 && cp <= 0xDBFF) {
        const int64_t lo = hex4(i + 6);
        if (lo < 0xDC00 || lo > 0xDFFF) throw ChatError("[json.exception.parse_error.101] surrogate U+D800..U+DBFF must be followed by U+DC00..U+DFFF");
        i += 11;
      } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
        throw ChatError("[json.exception.parse_error.101] surrogate U+DC00..U+DFFF must be preceded by U+D800..U+DBFF");
      } else {
        i += 5;
      }
    }
  }
  try {
    const Value v = json::parse(text);
    // (llama_json's overflow check: a float that does not fit is a parse error in nlohmann)
    (void)llama_json(v);
    return v;
  } catch (const std::runtime_error& e) {
    if (dynamic_cast<const ChatError*>(&e)) throw;
    throw ChatError(std::string("[json.exception.parse_error.101] ") + e.what());
  }
}

Value llama_json(const Value& v) {
  switch (v.kind()) {
    case Value::Kind::Int: {
      const std::string& d = v.int_digits();
      if (fits_int64(d)) return v;
      if (d[0] != '-') {
        errno = 0;
        const unsigned long long u = std::strtoull(d.c_str(), nullptr, 10);
        if (errno == 0) return Value::integer(int64_t(u));  // read back as int64: wraps
      }
      return Value::number(std::strtod(d.c_str(), nullptr));
    }
    case Value::Kind::Float:
      // A float that overflowed (1e999) is a parse error in nlohmann.
      if (!std::isfinite(v.as_double())) throw ChatError("[json.exception.out_of_range.406] number overflow parsing a float");
      return v;
    case Value::Kind::Array: {
      std::vector<Value> items;
      for (const auto& x : v.items()) items.push_back(llama_json(x));
      return Value::array(std::move(items));
    }
    case Value::Kind::Object: {
      Value o = Value::object();
      for (const auto& [k, x] : v.members()) o.set(k, llama_json(x));
      return o;
    }
    default: return v;
  }
}

}  // namespace eklow::text
