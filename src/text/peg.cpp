#include "text/peg.hpp"

#include <algorithm>
#include <cstdio>

namespace eklow::text::peg {

constexpr int kRuleRecursiveLimit = 64;

Utf8 parse_utf8(std::string_view s, size_t off) {
  if (off >= s.size()) return {Utf8::Incomplete, 0, 0};
  const unsigned char c = s[off];
  if (!(c & 0x80)) return {Utf8::Success, c, 1};
  if (!(c & 0x40)) return {Utf8::Invalid, 0, 1};
  auto at = [&](size_t i) { return static_cast<unsigned char>(s[off + i]); };
  if (!(c & 0x20)) {
    if (off + 1 >= s.size()) return {Utf8::Incomplete, 0, 1};
    if ((at(1) & 0xc0) != 0x80) return {Utf8::Invalid, 0, 1};
    return {Utf8::Success, uint32_t(((c & 0x1f) << 6) | (at(1) & 0x3f)), 2};
  }
  if (!(c & 0x10)) {
    for (size_t i = 1; i < 3; ++i) {
      if (off + i >= s.size()) return {Utf8::Incomplete, 0, i};
      if ((at(i) & 0xc0) != 0x80) return {Utf8::Invalid, 0, i};
    }
    return {Utf8::Success, uint32_t(((c & 0x0f) << 12) | ((at(1) & 0x3f) << 6) | (at(2) & 0x3f)), 3};
  }
  if (!(c & 0x08)) {
    for (size_t i = 1; i < 4; ++i) {
      if (off + i >= s.size()) return {Utf8::Incomplete, 0, i};
      if ((at(i) & 0xc0) != 0x80) return {Utf8::Invalid, 0, i};
    }
    return {Utf8::Success, uint32_t(((c & 0x07) << 18) | ((at(1) & 0x3f) << 12) | ((at(2) & 0x3f) << 6) | (at(3) & 0x3f)), 4};
  }
  return {Utf8::Invalid, 0, 1};
}

// ---- trie ----------------------------------------------------------------------------------------------------------------

Trie::Step Trie::next(std::string_view sv, const std::vector<int32_t>& token_map, size_t pos) const {
  if (!tokens.empty() && pos < token_map.size()) {
    const int32_t id = token_map[pos];
    if (id >= 0 && tokens.find(id) != tokens.end()) {
      size_t end = pos + 1;
      while (end < token_map.size() && token_map[end] < 0) ++end;
      return {Utf8::Success, Symbol::tok(id), end - pos};
    }
  }
  const Utf8 r = parse_utf8(sv, pos);
  return {r.status, Symbol::cp(r.codepoint), r.bytes};
}

Trie::Match Trie::check_at(std::string_view sv, const std::vector<int32_t>& token_map, size_t start) const {
  size_t current = 0, pos = start;
  while (pos < sv.size()) {
    const Step step = next(sv, token_map, pos);
    if (step.status != Utf8::Success) break;
    auto it = nodes[current].children.find(step.symbol);
    if (it == nodes[current].children.end()) return NoMatch;
    current = it->second;
    pos += step.bytes;
    if (nodes[current].pattern >= 0) return Complete;
  }
  if (current != 0) return Partial;
  return NoMatch;
}

size_t Trie::extend(size_t node, Symbol ch) {
  if (ch.token) tokens.insert(int32_t(ch.value));
  auto it = nodes[node].children.find(ch);
  if (it != nodes[node].children.end()) return it->second;
  nodes.emplace_back();
  const size_t child = nodes.size() - 1;
  nodes[node].children[ch] = child;
  return child;
}

int32_t Trie::mark(size_t node, int32_t value) {
  if (nodes[node].pattern < 0) nodes[node].pattern = value;
  return nodes[node].pattern;
}

// ---- arena ---------------------------------------------------------------------------------------------------------------

Id Arena::get_rule(const std::string& name) const {
  auto it = rules.find(name);
  if (it == rules.end()) throw std::runtime_error("Rule not found: " + name);
  return it->second;
}

void Arena::resolve_refs() {
  for (auto& p : parsers) {
    switch (p.kind) {
      case K_SEQUENCE:
      case K_CHOICE:
        for (auto& c : p.children) c = resolve_ref(c);
        break;
      case K_REPEAT:
      case K_AND:
      case K_NOT:
      case K_TAG:
      case K_ATOMIC:
      case K_GBNF:
      case K_SCHEMA:
        p.child = resolve_ref(p.child);
        break;
      case K_UNTIL:
        if (p.content != kInvalid) p.content = resolve_ref(p.content);
        for (auto& b : p.branches) {
          b.delimiter = resolve_ref(b.delimiter);
          if (b.rest != kInvalid) b.rest = resolve_ref(b.rest);
        }
        break;
      case K_RULE:
        p.child = resolve_ref(p.child);
        if (p.start != kInvalid) {
          p.start = resolve_ref(p.start);
          p.rest = resolve_ref(p.rest);
        }
        break;
      default: break;
    }
  }
  if (root != kInvalid) root = resolve_ref(root);
}

std::string format_rule_name(const std::string& name) {
  std::string out;
  bool in_invalid = false;
  for (char c : name) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
      out += c;
      in_invalid = false;
    } else if (!in_invalid) {
      out += '-';
      in_invalid = true;
    }
  }
  return out;
}

// ---- context ---------------------------------------------------------------------------------------------------------------

size_t Context::add_node(const std::string& rule, const std::string& tag, size_t start, size_t end, std::vector<size_t> children,
                         bool partial, std::vector<InvalidUtf8> invalid) {
  const size_t id = ast.size();
  ast.push_back({id, rule, tag, start, end, std::move(children), partial, std::move(invalid)});
  return id;
}

void Context::visit(const ParseResult& r, const std::function<void(const AstNode&)>& fn) const {
  for (size_t root : r.nodes) {
    std::vector<size_t> stack = {root};
    while (!stack.empty()) {
      const size_t cur = stack.back();
      stack.pop_back();
      const AstNode& n = ast[cur];
      fn(n);
      stack.insert(stack.end(), n.children.rbegin(), n.children.rend());
    }
  }
}

std::string Context::sanitized_text(const AstNode& n) const {
  const std::string_view text = n.start < input.size() ? std::string_view(input).substr(n.start, n.end - n.start) : std::string_view();
  if (n.invalid_utf8.empty()) return std::string(text);
  std::string out;
  size_t seg = n.start;
  for (const auto& inv : n.invalid_utf8) {
    out.append(text.data() + (seg - n.start), inv.pos - seg);
    out.append("\xEF\xBF\xBD");
    seg = inv.pos + inv.len;
  }
  out.append(text.data() + (seg - n.start), n.end - seg);
  return out;
}

// ---- executor ---------------------------------------------------------------------------------------------------------------

namespace {

bool is_hex_digit(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

struct Exec {
  const Arena& arena;
  Context& ctx;
  size_t start_pos;

  ParseResult res(Result t, size_t s) const {
    ParseResult r;
    r.type = t;
    r.start = r.end = s;
    return r;
  }
  ParseResult res(Result t, size_t s, size_t e) const {
    ParseResult r;
    r.type = t;
    r.start = s;
    r.end = e;
    return r;
  }
  ParseResult res(Result t, size_t s, size_t e, std::vector<size_t> nodes, std::vector<InvalidUtf8> inv = {}) const {
    ParseResult r;
    r.type = t;
    r.start = s;
    r.end = e;
    r.nodes = std::move(nodes);
    r.invalid_utf8 = std::move(inv);
    return r;
  }

  ParseResult run(const Parser& p) {
    switch (p.kind) {
      case K_EPS: return res(Result::Success, start_pos);
      case K_END: return res(start_pos >= ctx.input.size() ? Result::Success : Result::Fail, start_pos);
      case K_LITERAL: return literal(p);
      case K_TOKEN: return token(p);
      case K_SEQUENCE: return sequence(p);
      case K_CHOICE: return choice(p);
      case K_REPEAT: return repeat(p);
      case K_AND: {
        auto r = parse(arena, ctx, p.child, start_pos);
        return res(r.type, start_pos);
      }
      case K_NOT: {
        auto r = parse(arena, ctx, p.child, start_pos);
        if (r.success()) return res(Result::Fail, start_pos);
        if (r.need_more()) return res(Result::NeedMore, start_pos);
        return res(Result::Success, start_pos);
      }
      case K_ANY: {
        const Utf8 r = parse_utf8(ctx.input, start_pos);
        if (r.status == Utf8::Incomplete) return res(ctx.lenient ? Result::NeedMore : Result::Fail, start_pos);
        if (r.status == Utf8::Invalid) return res(Result::Fail, start_pos);
        return res(Result::Success, start_pos, start_pos + r.bytes);
      }
      case K_SPACE: {
        size_t pos = start_pos;
        while (pos < ctx.input.size()) {
          const unsigned char c = ctx.input[pos];
          if (c == ' ' || (c >= '\t' && c <= '\r')) ++pos;
          else break;
        }
        return res(Result::Success, start_pos, pos);
      }
      case K_CHARS: return chars(p);
      case K_STRING: return string(p);
      case K_UNTIL: return until(p);
      case K_SCHEMA:
      case K_GBNF: return parse(arena, ctx, p.child, start_pos);
      case K_RULE: return rule(p);
      case K_REF: return parse(arena, ctx, arena.get_rule(p.text), start_pos);
      case K_ATOMIC: {
        auto r = parse(arena, ctx, p.child, start_pos);
        if (r.need_more()) r.nodes.clear();
        return r;
      }
      case K_TAG: return tag(p);
    }
    return res(Result::Fail, start_pos);
  }

  ParseResult literal(const Parser& p) {
    size_t pos = start_pos;
    for (size_t i = 0; i < p.text.size(); ++i) {
      if (pos >= ctx.input.size()) {
        if (!ctx.lenient) return res(Result::Fail, start_pos);
        return res(Result::NeedMore, start_pos, pos);
      }
      if (ctx.input[pos] != p.text[i]) return res(Result::Fail, start_pos);
      ++pos;
    }
    return res(Result::Success, start_pos, pos);
  }

  ParseResult token(const Parser& p) {
    if (start_pos >= ctx.input.size()) {
      if (!ctx.lenient) return res(Result::Fail, start_pos);
      return res(Result::NeedMore, start_pos);
    }
    if (start_pos >= ctx.tokens.size() || ctx.tokens[start_pos] != p.token) return res(Result::Fail, start_pos);
    size_t pos = start_pos + 1;
    while (pos < ctx.input.size() && ctx.tokens[pos] == kNullToken) ++pos;
    return res(Result::Success, start_pos, pos);
  }

  ParseResult sequence(const Parser& p) {
    size_t pos = start_pos;
    std::vector<size_t> nodes;
    std::vector<InvalidUtf8> inv;
    for (Id child : p.children) {
      auto r = parse(arena, ctx, child, pos);
      if (r.fail()) return res(Result::Fail, start_pos, r.end);
      nodes.insert(nodes.end(), r.nodes.begin(), r.nodes.end());
      inv.insert(inv.end(), r.invalid_utf8.begin(), r.invalid_utf8.end());
      if (r.need_more()) return res(Result::NeedMore, start_pos, r.end, std::move(nodes), std::move(inv));
      pos = r.end;
    }
    return res(Result::Success, start_pos, pos, std::move(nodes), std::move(inv));
  }

  ParseResult choice(const Parser& p) {
    for (Id child : p.children) {
      auto r = parse(arena, ctx, child, start_pos);
      if (!r.fail()) return r;
    }
    return res(Result::Fail, start_pos);
  }

  ParseResult repeat(const Parser& p) {
    size_t pos = start_pos;
    int count = 0;
    std::vector<size_t> nodes;
    std::vector<InvalidUtf8> inv;
    while (p.max == -1 || count < p.max) {
      if (pos >= ctx.input.size()) break;
      auto r = parse(arena, ctx, p.child, pos);
      if (r.success()) {
        if (r.end == pos) break;
        nodes.insert(nodes.end(), r.nodes.begin(), r.nodes.end());
        inv.insert(inv.end(), r.invalid_utf8.begin(), r.invalid_utf8.end());
        pos = r.end;
        ++count;
        continue;
      }
      if (r.need_more()) {
        nodes.insert(nodes.end(), r.nodes.begin(), r.nodes.end());
        inv.insert(inv.end(), r.invalid_utf8.begin(), r.invalid_utf8.end());
        return res(Result::NeedMore, start_pos, r.end, std::move(nodes), std::move(inv));
      }
      break;
    }
    if (p.min > 0 && count < p.min) {
      if (pos >= ctx.input.size() && ctx.lenient) return res(Result::NeedMore, start_pos, pos, std::move(nodes), std::move(inv));
      return res(Result::Fail, start_pos, pos);
    }
    return res(Result::Success, start_pos, pos, std::move(nodes), std::move(inv));
  }

  ParseResult chars(const Parser& p) {
    size_t pos = start_pos;
    int count = 0;
    while (p.max == -1 || count < p.max) {
      const Utf8 r = parse_utf8(ctx.input, pos);
      if (r.status == Utf8::Incomplete) {
        if (count >= p.min) return res(Result::Success, start_pos, pos);
        if (!ctx.lenient) return res(Result::Fail, start_pos);
        return res(Result::NeedMore, start_pos, pos);
      }
      if (r.status == Utf8::Invalid) {
        if (count >= p.min) return res(Result::Success, start_pos, pos);
        return res(Result::Fail, start_pos);
      }
      bool m = false;
      for (const auto& rg : p.ranges)
        if (r.codepoint >= rg.start && r.codepoint <= rg.end) {
          m = true;
          break;
        }
      if (p.negated) m = !m;
      if (m) {
        pos += r.bytes;
        ++count;
      } else {
        break;
      }
    }
    if (count < p.min) {
      if (pos >= ctx.input.size() && ctx.lenient) return res(Result::NeedMore, start_pos, pos);
      return res(Result::Fail, start_pos, pos);
    }
    return res(Result::Success, start_pos, pos);
  }

  ParseResult unicode_escape(size_t start, size_t& pos) {
    ++pos;  // 'u'
    for (int i = 0; i < 4; ++i) {
      if (pos >= ctx.input.size()) {
        if (!ctx.lenient) return res(Result::Fail, start);
        return res(Result::NeedMore, start, pos);
      }
      if (!is_hex_digit(ctx.input[pos])) return res(Result::Fail, start);
      ++pos;
    }
    return res(Result::Success, start, pos);
  }

  ParseResult escape(size_t start, size_t& pos, char delimiter) {
    const size_t save = pos;
    ++pos;
    if (pos >= ctx.input.size()) {
      if (!ctx.lenient) return res(Result::Fail, start);
      pos = save;
      return res(Result::NeedMore, start, pos);
    }
    const char c = ctx.input[pos];
    if (c == delimiter || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
      ++pos;
      return res(Result::Success, start, pos);
    }
    if (c == 'u') {
      auto r = unicode_escape(start, pos);
      if (r.need_more()) {
        pos = save;
        return res(Result::NeedMore, start, pos);
      }
      return r;
    }
    return res(Result::Fail, start);
  }

  ParseResult string(const Parser& p) {
    size_t pos = start_pos;
    while (pos < ctx.input.size()) {
      const char c = ctx.input[pos];
      if (c == p.delimiter) return res(Result::Success, start_pos, pos);
      if (c == '\\') {
        auto r = escape(start_pos, pos, p.delimiter);
        if (!r.success()) return r;
      } else {
        const Utf8 u = parse_utf8(ctx.input, pos);
        if (u.status == Utf8::Incomplete) {
          if (!ctx.lenient) return res(Result::Fail, start_pos);
          return res(Result::NeedMore, start_pos, pos);
        }
        if (u.status == Utf8::Invalid) return res(Result::Fail, start_pos);
        pos += u.bytes;
      }
    }
    if (!ctx.lenient) return res(Result::Fail, start_pos, pos);
    return res(Result::NeedMore, start_pos, pos);
  }

  ParseResult until(const Parser& p) {
    if (p.include) return through(p);
    size_t pos = start_pos, last_valid = start_pos;
    std::vector<InvalidUtf8> inv;
    while (pos < ctx.input.size()) {
      const auto step = p.matcher.next(ctx.input, ctx.tokens, pos);
      if (step.status == Utf8::Incomplete && ctx.lenient) return res(Result::NeedMore, start_pos, last_valid, {}, std::move(inv));
      if (step.status != Utf8::Success) {
        inv.push_back({pos, step.bytes});
        pos += step.bytes;
        last_valid = pos;
        continue;
      }
      const auto m = p.matcher.check_at(ctx.input, ctx.tokens, pos);
      if (m == Trie::Complete) return res(Result::Success, start_pos, pos, {}, std::move(inv));
      if (m == Trie::Partial && !ctx.complete) return res(Result::Success, start_pos, pos, {}, std::move(inv));
      pos += step.bytes;
      last_valid = pos;
    }
    if (last_valid == ctx.input.size() && ctx.lenient) return res(Result::NeedMore, start_pos, last_valid, {}, std::move(inv));
    return res(Result::Success, start_pos, last_valid, {}, std::move(inv));
  }

  ParseResult through(const Parser& p) {
    auto content = parse(arena, ctx, p.content, start_pos);
    if (content.fail() || content.need_more()) return content;
    const size_t pos = content.end;
    for (const auto& b : p.branches) {
      auto nodes = content.nodes;
      auto inv = content.invalid_utf8;
      size_t end = pos;
      bool matched = true;
      for (Id id : {b.delimiter, b.rest}) {
        if (id == kInvalid) continue;
        auto r = parse(arena, ctx, id, end);
        if (r.fail()) {
          matched = false;
          break;
        }
        nodes.insert(nodes.end(), r.nodes.begin(), r.nodes.end());
        inv.insert(inv.end(), r.invalid_utf8.begin(), r.invalid_utf8.end());
        end = r.end;
        if (r.need_more()) return res(Result::NeedMore, start_pos, end, std::move(nodes), std::move(inv));
      }
      if (matched) return res(Result::Success, start_pos, end, std::move(nodes), std::move(inv));
    }
    if (p.optional && pos == ctx.input.size()) {
      return res(ctx.lenient ? Result::NeedMore : Result::Success, start_pos, pos, std::move(content.nodes), std::move(content.invalid_utf8));
    }
    return res(Result::Fail, start_pos, pos);
  }

  ParseResult rule(const Parser& p) {
    if (ctx.rule_depth[p.child] >= kRuleRecursiveLimit)
      throw RecursionError("input is nested more than " + std::to_string(kRuleRecursiveLimit) + " levels deep");
    ctx.rule_depth[p.child]++;
    auto r = parse(arena, ctx, p.child, start_pos);
    ctx.rule_depth[p.child]--;
    if (!r.fail()) {
      const size_t id = ctx.add_node(p.text, "", r.start, r.end, std::move(r.nodes), r.need_more(), r.invalid_utf8);
      return res(r.type, r.start, r.end, {id}, std::move(r.invalid_utf8));
    }
    return r;
  }

  ParseResult tag(const Parser& p) {
    auto r = parse(arena, ctx, p.child, start_pos);
    if (!r.fail()) {
      const size_t id = ctx.add_node("", p.text, r.start, r.end, std::move(r.nodes), r.need_more(), r.invalid_utf8);
      return res(r.type, r.start, r.end, {id}, std::move(r.invalid_utf8));
    }
    return r;
  }
};

}  // namespace

ParseResult parse(const Arena& a, Context& ctx, Id id, size_t start) {
  Exec e{a, ctx, start};
  return e.run(a.parsers.at(id));
}

// ---- builder ---------------------------------------------------------------------------------------------------------------

P P::operator+(const P& o) const { return b_->sequence(std::vector<Id>{id_, o.id_}); }
P P::operator<<(const P& o) const { return b_->sequence(std::vector<Id>{id_, b_->space().id(), o.id_}); }
P P::operator|(const P& o) const { return b_->choice(std::vector<Id>{id_, o.id_}); }
P P::operator+(const std::string& s) const { return *this + b_->literal(s); }
P P::operator<<(const std::string& s) const { return *this << b_->literal(s); }
P P::operator|(const std::string& s) const { return *this | b_->literal(s); }
P& P::operator+=(const P& o) {
  id_ = b_->sequence(std::vector<Id>{id_, o.id_}).id();
  return *this;
}
P& P::operator|=(const P& o) {
  id_ = b_->choice(std::vector<Id>{id_, o.id_}).id();
  return *this;
}

P Builder::eps() {
  Parser p;
  p.kind = K_EPS;
  return add(std::move(p));
}
P Builder::end() {
  Parser p;
  p.kind = K_END;
  return add(std::move(p));
}
P Builder::literal(const std::string& s) {
  Parser p;
  p.kind = K_LITERAL;
  p.text = s;
  return add(std::move(p));
}
P Builder::token(const std::string& piece) {
  const int32_t t = arena.token_id(piece);
  if (t == kNullToken) return literal(piece);
  Parser p;
  p.kind = K_TOKEN;
  p.token = t;
  p.text = piece;
  return add(std::move(p));
}
P Builder::sequence(const std::vector<Id>& ids) {
  std::vector<Id> flat;
  for (Id id : ids) {
    const Parser& p = arena.get(id);
    if (p.kind == K_SEQUENCE) flat.insert(flat.end(), p.children.begin(), p.children.end());
    else flat.push_back(id);
  }
  Parser p;
  p.kind = K_SEQUENCE;
  p.children = std::move(flat);
  return add(std::move(p));
}
P Builder::sequence(const std::vector<P>& ps) {
  std::vector<Id> ids;
  for (const auto& p : ps) ids.push_back(p.id());
  return sequence(ids);
}
P Builder::choice(const std::vector<Id>& ids) {
  std::vector<Id> flat;
  for (Id id : ids) {
    const Parser& p = arena.get(id);
    if (p.kind == K_CHOICE) flat.insert(flat.end(), p.children.begin(), p.children.end());
    else flat.push_back(id);
  }
  Parser p;
  p.kind = K_CHOICE;
  p.children = std::move(flat);
  return add(std::move(p));
}
P Builder::choice(const std::vector<P>& ps) {
  std::vector<Id> ids;
  for (const auto& p : ps) ids.push_back(p.id());
  return choice(ids);
}
P Builder::repeat(const P& c, int min, int max) {
  Parser p;
  p.kind = K_REPEAT;
  p.child = c.id();
  p.min = min;
  p.max = max;
  return add(std::move(p));
}
P Builder::peek(const P& c) {
  Parser p;
  p.kind = K_AND;
  p.child = c.id();
  return add(std::move(p));
}
P Builder::negate(const P& c) {
  Parser p;
  p.kind = K_NOT;
  p.child = c.id();
  return add(std::move(p));
}
P Builder::any() {
  Parser p;
  p.kind = K_ANY;
  return add(std::move(p));
}
P Builder::space() {
  Parser p;
  p.kind = K_SPACE;
  return add(std::move(p));
}
P Builder::chars(const std::string& classes, int min, int max) {
  Parser p;
  p.kind = K_CHARS;
  p.text = classes;
  p.min = min;
  p.max = max;
  std::string content = classes;
  if (content.front() == '[') content = content.substr(1);
  if (content.back() == ']') content.pop_back();
  if (!content.empty() && content.front() == '^') {
    p.negated = true;
    content = content.substr(1);
  }
  size_t i = 0;
  while (i < content.size()) {
    const uint32_t s = static_cast<unsigned char>(content[i]);
    i += 1;
    if (i + 1 < content.size() && content[i] == '-') {
      const uint32_t e = static_cast<unsigned char>(content[i + 1]);
      p.ranges.push_back({s, e});
      i += 2;
    } else {
      p.ranges.push_back({s, s});
    }
  }
  return add(std::move(p));
}
P Builder::ref(const std::string& name) {
  Parser p;
  p.kind = K_REF;
  p.text = name;
  return add(std::move(p));
}

namespace {

// the delimiters a parser matches, into the trie from each node in `from`; returns the end nodes
std::set<size_t> insert_delimiter(Trie& trie, const Arena& arena, Id id, std::set<size_t> from = {0}) {
  const Parser& p = arena.get(id);
  switch (p.kind) {
    case K_TAG:
    case K_ATOMIC: return insert_delimiter(trie, arena, p.child, std::move(from));
    case K_LITERAL: {
      std::set<size_t> ends;
      for (size_t node : from) {
        size_t pos = 0;
        while (pos < p.text.size()) {
          const Utf8 r = parse_utf8(p.text, pos);
          if (r.status != Utf8::Success) break;
          node = trie.extend(node, Symbol::cp(r.codepoint));
          pos += r.bytes;
        }
        ends.insert(node);
      }
      return ends;
    }
    case K_TOKEN: {
      std::set<size_t> ends;
      for (size_t node : from) ends.insert(trie.extend(node, Symbol::tok(p.token)));
      return ends;
    }
    case K_CHOICE: {
      std::set<size_t> ends;
      for (Id c : p.children) {
        auto e = insert_delimiter(trie, arena, c, from);
        ends.insert(e.begin(), e.end());
      }
      return ends;
    }
    case K_SEQUENCE:
      for (Id c : p.children) from = insert_delimiter(trie, arena, c, std::move(from));
      return from;
    default:
      throw std::invalid_argument(
          "a delimiter may only be a sequence of literals, tokens, and choices of them, possibly wrapped in tags and atomics");
  }
}

Trie build_until_matcher(const Arena& arena, const std::vector<Branch>& branches, bool include) {
  Trie m;
  for (size_t b = 0; b < branches.size(); ++b) {
    for (size_t end : insert_delimiter(m, arena, branches[b].delimiter)) {
      if (end == 0) throw std::invalid_argument("delimiter must not match the empty string");
      const int32_t owner = m.mark(end, int32_t(b));
      if (owner != int32_t(b) && include)
        throw std::invalid_argument("until branches " + std::to_string(owner) + " and " + std::to_string(b) + " must not share a delimiter");
    }
  }
  return m;
}

}  // namespace

P Builder::until_one_of(const std::vector<std::string>& delimiters) {
  Parser p;
  p.kind = K_UNTIL;
  for (const auto& d : delimiters) p.branches.push_back({literal(d).id()});
  p.matcher = build_until_matcher(arena, p.branches, p.include);
  return add(std::move(p));
}
P Builder::until(const P& delimiter) {
  Parser p;
  p.kind = K_UNTIL;
  p.branches = {{delimiter.id()}};
  p.matcher = build_until_matcher(arena, p.branches, p.include);
  return add(std::move(p));
}
P Builder::through(const P& content, const std::vector<Branch>& branches, bool optional) {
  if (branches.empty()) throw std::runtime_error("through requires at least one branch");
  Parser p;
  p.kind = K_UNTIL;
  p.branches = branches;
  p.include = true;
  p.optional = optional;
  p.content = content.id();
  p.matcher = build_until_matcher(arena, p.branches, p.include);
  return add(std::move(p));
}
P Builder::string_content(char delimiter) {
  Parser p;
  p.kind = K_STRING;
  p.delimiter = delimiter;
  return add(std::move(p));
}
P Builder::schema(const P& c, const std::string& name, std::shared_ptr<const void> doc, const eklow::text::SchemaNode& node, bool raw) {
  Parser p;
  p.kind = K_SCHEMA;
  p.child = c.id();
  p.text = name;
  p.doc = std::move(doc);
  p.node = &node;
  p.raw = raw;
  return add(std::move(p));
}
P Builder::rule(const std::string& name, const P& c, bool trigger) {
  const std::string clean = format_rule_name(name);
  Parser p;
  p.kind = K_RULE;
  p.text = clean;
  p.child = c.id();
  p.trigger = trigger;
  arena.parsers.push_back(std::move(p));
  arena.rules[clean] = arena.parsers.size() - 1;
  return ref(clean);
}
P Builder::rule(const std::string& name, const std::function<P()>& fn, bool trigger) {
  const std::string clean = format_rule_name(name);
  if (arena.has_rule(clean)) return ref(clean);
  P placeholder = any();
  {
    Parser p;
    p.kind = K_RULE;
    p.text = clean;
    p.child = placeholder.id();
    p.trigger = trigger;
    arena.parsers.push_back(std::move(p));
    arena.rules[clean] = arena.parsers.size() - 1;
  }
  P parser = fn();
  Parser p;
  p.kind = K_RULE;
  p.text = clean;
  p.child = parser.id();
  p.trigger = trigger;
  arena.parsers.push_back(std::move(p));
  arena.rules[clean] = arena.parsers.size() - 1;
  return ref(clean);
}
P Builder::trigger_rule(const std::string& name, const P& start, const P& rest) {
  Trie scratch;
  if (insert_delimiter(scratch, arena, start.id()).count(0)) throw std::invalid_argument("trigger start must not match the empty string");
  const std::string clean = format_rule_name(name);
  Parser p;
  p.kind = K_RULE;
  p.text = clean;
  p.child = (start + rest).id();
  p.trigger = true;
  p.start = start.id();
  p.rest = rest.id();
  arena.parsers.push_back(std::move(p));
  arena.rules[clean] = arena.parsers.size() - 1;
  return ref(clean);
}
P Builder::atomic(const P& c) {
  Parser p;
  p.kind = K_ATOMIC;
  p.child = c.id();
  return add(std::move(p));
}
P Builder::tag(const std::string& t, const P& c) {
  Parser p;
  p.kind = K_TAG;
  p.text = t;
  p.child = c.id();
  return add(std::move(p));
}
P Builder::gbnf(const P& c, const std::string& grammar) {
  Parser p;
  p.kind = K_GBNF;
  p.child = c.id();
  p.text = grammar;
  return add(std::move(p));
}

P Builder::json_number() {
  return rule("json-number", std::function<P()>([this]() {
    auto digit1_9 = chars("[1-9]", 1, 1);
    auto digits = chars("[0-9]");
    auto int_part = choice(std::vector<P>{literal("0"), sequence(std::vector<P>{digit1_9, chars("[0-9]", 0, -1)})});
    auto frac = sequence(std::vector<P>{literal("."), digits});
    auto exp = sequence(std::vector<P>{choice(std::vector<P>{literal("e"), literal("E")}), optional(chars("[+-]", 1, 1)), digits});
    auto not_number_continuation = negate(chars("[0-9.eE+-]", 1, 1));
    return sequence(std::vector<P>{optional(literal("-")), int_part, optional(frac), optional(exp), not_number_continuation});
  }));
}
P Builder::json_string() {
  return rule("json-string", std::function<P()>([this]() {
    return sequence(std::vector<P>{literal("\""), string_content('"'), literal("\"")});
  }));
}
P Builder::json_bool() {
  return rule("json-bool", std::function<P()>([this]() { return choice(std::vector<P>{literal("true"), literal("false")}); }));
}
P Builder::json_null() {
  return rule("json-null", std::function<P()>([this]() { return literal("null"); }));
}
P Builder::json_object() {
  return rule("json-object", std::function<P()>([this]() {
    auto ws = space();
    auto member = sequence(std::vector<P>{json_string(), ws, literal(":"), ws, json()});
    auto members = sequence(std::vector<P>{member, zero_or_more(sequence(std::vector<P>{ws, literal(","), ws, member}))});
    return sequence(std::vector<P>{literal("{"), ws, choice(std::vector<P>{literal("}"), sequence(std::vector<P>{members, ws, literal("}")})})});
  }));
}
P Builder::json_array() {
  return rule("json-array", std::function<P()>([this]() {
    auto ws = space();
    auto elements = sequence(std::vector<P>{json(), zero_or_more(sequence(std::vector<P>{ws, literal(","), ws, json()}))});
    return sequence(std::vector<P>{literal("["), ws, choice(std::vector<P>{literal("]"), sequence(std::vector<P>{elements, ws, literal("]")})})});
  }));
}
P Builder::json() {
  return rule("json-value", std::function<P()>([this]() {
    return choice(std::vector<P>{json_object(), json_array(), json_string(), json_number(), json_bool(), json_null()});
  }));
}

Arena Builder::build() {
  arena.resolve_refs();
  return std::move(arena);
}

}  // namespace eklow::text::peg
