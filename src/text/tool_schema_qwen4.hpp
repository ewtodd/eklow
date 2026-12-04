// llama.cpp 59b71652's JSON schema subset (common/json-schema.{h,cpp}): the document the Qwen 4 parser reads a tool's parameters
// into. It decides which schemas llama-server refuses (the request fails with "JSON schema error at PATH: ..."), what kinds of
// value a parameter may hold (a string parameter is read raw, any other as JSON), and what the tool-call grammar allows for each.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/json_value.hpp"

namespace eklow::text {

struct SchemaNode {
  enum Kind { Any, Ref, AnyOf, AllOf, Const, Enum, Null, Boolean, Number, Integer, String, Array, Tuple, Object };
  enum ValueType { TNull, TBoolean, TNumber, TInteger, TString, TArray, TObject };
  enum Format { FNone, FUuid, FDate, FTime, FDateTime };

  struct TypeSet {
    uint32_t mask = 0;
    void add(ValueType t) { mask |= 1u << t; }
    bool has(ValueType t) const { return (mask >> t) & 1u; }
    bool is_only(ValueType t) const { return mask == (1u << t); }
    static TypeSet all() { return {0x7f}; }
  };

  struct Property {
    std::string name;
    std::unique_ptr<SchemaNode> schema;
    bool required = false;
  };

  Kind kind = Any;
  std::string ref;                                 // Ref
  const SchemaNode* target = nullptr;              // Ref: owned by the document's refs
  std::vector<std::unique_ptr<SchemaNode>> children;  // AnyOf, AllOf, Tuple (the items)
  json::Value value;                               // Const
  std::vector<json::Value> values;                 // Enum
  int64_t minimum = INT64_MIN, maximum = INT64_MAX;  // Integer, inclusive; the extremes mean unbounded
  std::string pattern;                             // String
  Format format = FNone;
  int min_length = 0, max_length = -1;
  std::unique_ptr<SchemaNode> items;               // Array (an Any when "items" is absent)
  int min_items = 0, max_items = -1;
  std::vector<Property> properties;                // Object, in schema order
  std::unique_ptr<SchemaNode> additional;          // Object: null when not allowed

  TypeSet value_types() const;
  bool may_be_string() const;
};

struct SchemaDocument {
  std::unique_ptr<SchemaNode> root;
  std::map<std::string, std::unique_ptr<SchemaNode>> refs;
};

// Throws ChatError (text/chat.hpp) with llama.cpp's message when the schema falls outside the supported subset.
std::shared_ptr<const SchemaDocument> schema_from_json(const json::Value& schema);

}  // namespace eklow::text
