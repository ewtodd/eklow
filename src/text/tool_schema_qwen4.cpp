#include "text/tool_schema_qwen4.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <unordered_set>

#include "text/chat.hpp"

namespace eklow::text {

namespace {

using json::Value;
using Node = SchemaNode;

constexpr int kLimit = 128;

struct Guard {
  int& depth;
  explicit Guard(int& d) : depth(d) {
    if (++depth > kLimit) throw ChatError("JSON schema is nested more than 128 levels deep");
  }
  ~Guard() { --depth; }
};

[[noreturn]] void fail(const std::string& path, const std::string& msg) { throw ChatError("JSON schema error at " + path + ": " + msg); }

bool contains(const Value& v, std::string_view k) { return v.is_object() && v.find(k) != nullptr; }
const Value& at(const Value& v, std::string_view k) { return *v.find(k); }

// get<int64_t>: an integer above INT64_MAX (kept unsigned by nlohmann) wraps
int64_t as_int64(const Value& v) {
  const std::string& d = v.int_digits();
  if (!d.empty() && d[0] == '-') return std::strtoll(d.c_str(), nullptr, 10);
  return int64_t(std::strtoull(d.c_str(), nullptr, 10));
}

// x86's conversion of a double that does not fit: the most negative integer
int64_t double_to_int64(double d) {
  if (!(d > -9223372036854775808.0 && d < 9223372036854775808.0)) return INT64_MIN;
  return int64_t(d);
}

class Builder {
 public:
  Builder(const Value& root, SchemaDocument& doc) : root_(root), doc_(doc) {}

  std::unique_ptr<Node> build() {
    auto node = build_node(root_, "#");
    for (auto& e : refs_) doc_.refs[e.first] = std::move(e.second);
    for (Node* r : pending_) r->target = doc_.refs.at(r->ref).get();
    return node;
  }

 private:
  const Value& root_;
  SchemaDocument& doc_;
  std::map<std::string, std::unique_ptr<Node>> refs_;
  std::vector<Node*> pending_;
  int depth_ = 0;

  static int get_count(const Value& schema, const std::string& key, const std::string& path, int def) {
    if (!contains(schema, key)) return def;
    const Value& v = at(schema, key);
    // is_number_integer: an integer kind; get<int> narrows an int64
    if (!v.is_int() || int(as_int64(v)) < 0) fail(path, key + " must be a non-negative integer");
    return int(as_int64(v));
  }

  static int64_t get_bound(const Value& schema, const std::string& key, const std::string& path, bool round_up) {
    const Value& v = at(schema, key);
    if (v.is_int()) return as_int64(v);
    if (!v.is_float()) fail(path, key + " must be a number");
    const double d = v.as_double();
    return double_to_int64(round_up ? std::ceil(d) : std::floor(d));
  }

  static Node::Format get_format(const Value& schema, const std::string& path) {
    if (!contains(schema, "format")) return Node::FNone;
    const Value& v = at(schema, "format");
    if (!v.is_string()) fail(path, "format must be a string");
    const std::string& f = v.as_string();
    if (f == "date") return Node::FDate;
    if (f == "time") return Node::FTime;
    if (f == "date-time") return Node::FDateTime;
    if (f == "uuid" || (f.size() == 5 && f.compare(0, 4, "uuid") == 0 && f[4] >= '1' && f[4] <= '5')) return Node::FUuid;
    return Node::FNone;
  }

  const Value& resolve_ref(const std::string& ref, const std::string& path) {
    const Value* target = &root_;
    std::vector<std::string> tokens;
    {
      const std::string s = ref.substr(1);
      size_t start = 0, end = s.find('/');
      while (end != std::string::npos) {
        tokens.push_back(s.substr(start, end - start));
        start = end + 1;
        end = s.find('/', start);
      }
      tokens.push_back(s.substr(start));
    }
    for (size_t i = 1; i < tokens.size(); ++i) {
      const std::string& sel = tokens[i];
      if (target->is_object() && target->find(sel)) {
        target = target->find(sel);
      } else if (target->is_array()) {
        size_t idx;
        {
          // std::stoull: leading white space, a sign, digits; anything else (or an overflow) is an error
          const char* b = sel.c_str();
          char* e = nullptr;
          errno = 0;
          const unsigned long long v = std::strtoull(b, &e, 10);
          idx = (e == b || errno == ERANGE) ? target->items().size() : size_t(v);
        }
        if (idx >= target->items().size()) fail(path, "cannot resolve $ref " + ref + ", " + sel + " is out of range");
        target = &target->items()[idx];
      } else {
        fail(path, "cannot resolve $ref " + ref + ", " + sel + " not found");
      }
    }
    return *target;
  }

  std::unique_ptr<Node> build_ref(const Value& value, const std::string& path) {
    if (!value.is_string()) fail(path, "$ref must be a string");
    const std::string ref = value.as_string();
    if (ref.compare(0, 2, "#/") != 0) fail(path, "unsupported $ref " + ref + ", only references into the same document are supported");
    if (refs_.find(ref) == refs_.end()) {
      refs_[ref] = nullptr;
      refs_[ref] = build_node(resolve_ref(ref, path), ref);
    }
    auto node = std::make_unique<Node>();
    node->kind = Node::Ref;
    node->ref = ref;
    pending_.push_back(node.get());
    return node;
  }

  std::unique_ptr<Node> build_alternatives(Node::Kind kind, const Value& alts, const std::string& path) {
    if (!alts.is_array()) fail(path, "must be an array of schemas");
    if (alts.items().empty()) fail(path, "must not be empty");
    auto node = std::make_unique<Node>();
    node->kind = kind;
    size_t i = 0;
    for (const auto& alt : alts.items()) node->children.push_back(build_node(alt, path + "/" + std::to_string(i++)));
    return node;
  }

  static std::unique_ptr<Node> any() {
    auto n = std::make_unique<Node>();
    n->kind = Node::Any;
    return n;
  }

  std::unique_ptr<Node> build_object(const Value& schema, const std::string& path) {
    auto node = std::make_unique<Node>();
    node->kind = Node::Object;
    std::unordered_set<std::string> required;
    if (contains(schema, "required") && at(schema, "required").is_array())
      for (const auto& name : at(schema, "required").items())
        if (name.is_string()) required.insert(name.as_string());
    if (contains(schema, "properties")) {
      const Value& props = at(schema, "properties");
      if (!props.is_object()) fail(path, "properties must be an object");
      for (const auto& [name, prop] : props.members()) {
        Node::Property p;
        p.name = name;
        p.schema = build_node(prop, path + "/properties/" + name);
        p.required = required.count(name) > 0;
        node->properties.push_back(std::move(p));
      }
    }
    if (contains(schema, "additionalProperties")) {
      const Value& add = at(schema, "additionalProperties");
      if (add.is_bool()) {
        if (add.as_bool()) node->additional = any();
      } else if (add.is_object()) {
        node->additional = build_node(add, path + "/additionalProperties");
      } else {
        fail(path, "additionalProperties must be a boolean or a schema");
      }
    } else if (!contains(schema, "properties")) {
      node->additional = any();
    }
    return node;
  }

  std::unique_ptr<Node> build_array(const Value& schema, const std::string& path) {
    auto node = std::make_unique<Node>();
    node->kind = Node::Array;
    if (contains(schema, "items") || contains(schema, "prefixItems")) {
      const std::string key = contains(schema, "items") ? "items" : "prefixItems";
      const Value& items = at(schema, key);
      if (items.is_array()) {
        auto tuple = std::make_unique<Node>();
        tuple->kind = Node::Tuple;
        size_t i = 0;
        for (const auto& item : items.items()) tuple->children.push_back(build_node(item, path + "/" + key + "/" + std::to_string(i++)));
        return tuple;
      }
      node->items = build_node(items, path + "/" + key);
    } else {
      node->items = any();
    }
    node->min_items = get_count(schema, "minItems", path, 0);
    node->max_items = get_count(schema, "maxItems", path, -1);
    return node;
  }

  std::unique_ptr<Node> build_string(const Value& schema, const std::string& path) {
    auto node = std::make_unique<Node>();
    node->kind = Node::String;
    if (contains(schema, "pattern")) {
      const Value& p = at(schema, "pattern");
      if (!p.is_string()) fail(path, "pattern must be a string");
      node->pattern = p.as_string();
    }
    node->format = get_format(schema, path);
    node->min_length = get_count(schema, "minLength", path, 0);
    node->max_length = get_count(schema, "maxLength", path, -1);
    return node;
  }

  std::unique_ptr<Node> build_integer(const Value& schema, const std::string& path) {
    auto node = std::make_unique<Node>();
    node->kind = Node::Integer;
    auto wrap = [](int64_t v, int64_t d) { return int64_t(uint64_t(v) + uint64_t(d)); };
    if (contains(schema, "minimum")) node->minimum = get_bound(schema, "minimum", path, true);
    else if (contains(schema, "exclusiveMinimum")) node->minimum = wrap(get_bound(schema, "exclusiveMinimum", path, false), 1);
    if (contains(schema, "maximum")) node->maximum = get_bound(schema, "maximum", path, false);
    else if (contains(schema, "exclusiveMaximum")) node->maximum = wrap(get_bound(schema, "exclusiveMaximum", path, true), -1);
    return node;
  }

  std::unique_ptr<Node> build_node(const Value& schema, const std::string& path) {
    Guard g(depth_);
    return build_node_impl(schema, path);
  }

  std::unique_ptr<Node> leaf(Node::Kind k) {
    auto n = std::make_unique<Node>();
    n->kind = k;
    return n;
  }

  std::unique_ptr<Node> build_node_impl(const Value& schema, const std::string& path) {
    if (schema.is_bool()) {
      if (schema.as_bool()) return any();
      fail(path, "false schema is not supported");
    }
    if (!schema.is_object()) fail(path, "schema must be an object");
    if (contains(schema, "$ref")) return build_ref(at(schema, "$ref"), path);
    if (contains(schema, "oneOf") || contains(schema, "anyOf")) {
      const std::string key = contains(schema, "oneOf") ? "oneOf" : "anyOf";
      return build_alternatives(Node::AnyOf, at(schema, key), path + "/" + key);
    }
    Value type;
    if (contains(schema, "type")) type = at(schema, "type");
    if (type.is_array()) {
      if (type.items().empty()) fail(path, "type must not be empty");
      auto node = leaf(Node::AnyOf);
      size_t i = 0;
      for (const auto& t : type.items()) {
        Value alt = schema;
        alt.set("type", t);
        node->children.push_back(build_node(alt, path + "/type/" + std::to_string(i++)));
      }
      return node;
    }
    if (contains(schema, "const")) {
      auto n = leaf(Node::Const);
      n->value = at(schema, "const");
      return n;
    }
    if (contains(schema, "enum")) {
      const Value& values = at(schema, "enum");
      if (!values.is_array() || values.items().empty()) fail(path, "enum must be a non-empty array");
      auto n = leaf(Node::Enum);
      for (const auto& v : values.items()) n->values.push_back(v);
      return n;
    }
    if (!type.is_null() && !type.is_string()) fail(path, "type must be a string or an array of strings");
    const std::string type_name = type.is_string() ? type.as_string() : "";
    const bool has_properties =
        contains(schema, "properties") || (contains(schema, "additionalProperties") && !(at(schema, "additionalProperties").is_bool() && at(schema, "additionalProperties").as_bool()));
    if (type_name.empty()) {
      if (has_properties) return build_object(schema, path);
      if (contains(schema, "allOf")) return build_alternatives(Node::AllOf, at(schema, "allOf"), path + "/allOf");
      if (contains(schema, "items") || contains(schema, "prefixItems")) return build_array(schema, path);
      if (contains(schema, "pattern") || contains(schema, "minLength") || contains(schema, "maxLength") ||
          get_format(schema, path) != Node::FNone)
        return build_string(schema, path);
      return any();
    }
    if (type_name == "object") {
      if (!has_properties && contains(schema, "allOf")) return build_alternatives(Node::AllOf, at(schema, "allOf"), path + "/allOf");
      return build_object(schema, path);
    }
    if (type_name == "string") {
      if (contains(schema, "allOf")) return build_alternatives(Node::AllOf, at(schema, "allOf"), path + "/allOf");
      return build_string(schema, path);
    }
    if (type_name == "array") return build_array(schema, path);
    if (type_name == "integer") return build_integer(schema, path);
    if (type_name == "number") return leaf(Node::Number);
    if (type_name == "boolean") return leaf(Node::Boolean);
    if (type_name == "null") return leaf(Node::Null);
    fail(path, "unrecognized type " + type_name);
  }
};

SchemaNode::ValueType json_type(const Value& v) {
  if (v.is_null()) return Node::TNull;
  if (v.is_bool()) return Node::TBoolean;
  if (v.is_int()) return Node::TInteger;
  if (v.is_float()) return Node::TNumber;
  if (v.is_string()) return Node::TString;
  if (v.is_array()) return Node::TArray;
  return Node::TObject;
}

Node::TypeSet types_impl(const Node& s, std::unordered_set<const Node*>& visited, int& depth) {
  Guard g(depth);
  Node::TypeSet t;
  switch (s.kind) {
    case Node::Any: return Node::TypeSet::all();
    case Node::Null: t.add(Node::TNull); return t;
    case Node::Boolean: t.add(Node::TBoolean); return t;
    case Node::Number: t.add(Node::TNumber); t.add(Node::TInteger); return t;
    case Node::Integer: t.add(Node::TInteger); return t;
    case Node::String: t.add(Node::TString); return t;
    case Node::Array:
    case Node::Tuple: t.add(Node::TArray); return t;
    case Node::Object: t.add(Node::TObject); return t;
    case Node::Const: t.add(json_type(s.value)); return t;
    case Node::Enum:
      for (const auto& v : s.values) t.add(json_type(v));
      return t;
    case Node::Ref: {
      if (!s.target || !visited.insert(s.target).second) return t;
      auto r = types_impl(*s.target, visited, depth);
      visited.erase(s.target);
      return r;
    }
    case Node::AnyOf:
      for (const auto& c : s.children) t.mask |= types_impl(*c, visited, depth).mask;
      return t;
    case Node::AllOf: {
      t = Node::TypeSet::all();
      for (const auto& c : s.children) t.mask &= types_impl(*c, visited, depth).mask;
      return t;
    }
  }
  return t;
}

bool string_impl(const Node& s, std::unordered_set<const Node*>& visited, int& depth) {
  Guard g(depth);
  switch (s.kind) {
    case Node::String: return true;
    case Node::Const: return s.value.is_string();
    case Node::Enum:
      for (const auto& v : s.values)
        if (v.is_string()) return true;
      return false;
    case Node::Ref: {
      if (!s.target || !visited.insert(s.target).second) return false;
      const bool r = string_impl(*s.target, visited, depth);
      visited.erase(s.target);
      return r;
    }
    case Node::AnyOf:
      for (const auto& c : s.children)
        if (string_impl(*c, visited, depth)) return true;
      return false;
    case Node::AllOf: {
      bool any_string = false;
      for (const auto& c : s.children) {
        if (c->kind == Node::Any) continue;
        if (!string_impl(*c, visited, depth)) return false;
        any_string = true;
      }
      return any_string;
    }
    default: return false;
  }
}

}  // namespace

Node::TypeSet SchemaNode::value_types() const {
  std::unordered_set<const Node*> visited;
  int depth = 0;
  return types_impl(*this, visited, depth);
}

bool SchemaNode::may_be_string() const {
  std::unordered_set<const Node*> visited;
  int depth = 0;
  return string_impl(*this, visited, depth);
}

std::shared_ptr<const SchemaDocument> schema_from_json(const Value& schema) {
  auto doc = std::make_shared<SchemaDocument>();
  doc->root = Builder(schema, *doc).build();
  return doc;
}

}  // namespace eklow::text
