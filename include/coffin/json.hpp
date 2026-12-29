// Coffin.cpp -- minimal JSON value / parser / serializer (no external deps).
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Json() : type_(Type::Null) {}
  Json(std::nullptr_t) : type_(Type::Null) {}
  Json(bool b) : type_(Type::Bool), bool_(b) {}
  Json(double n) : type_(Type::Number), num_(n) {}
  Json(int n) : type_(Type::Number), num_(static_cast<double>(n)) {}
  Json(int64_t n) : type_(Type::Number), num_(static_cast<double>(n)) {}
  Json(size_t n) : type_(Type::Number), num_(static_cast<double>(n)) {}
  Json(const char* s) : type_(Type::String), str_(s ? s : "") {}
  Json(std::string s) : type_(Type::String), str_(std::move(s)) {}

  static Json array();
  static Json object();
  static Json parse(const std::string& text);          // throws std::runtime_error
  static Json parse_file(const std::string& path);     // throws std::runtime_error
  static Json load(const std::string& path) { return parse_file(path); }  // alias

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  bool as_bool(bool def = false) const { return type_ == Type::Bool ? bool_ : def; }
  double as_number(double def = 0.0) const { return type_ == Type::Number ? num_ : def; }
  float as_float(float def = 0.0f) const { return type_ == Type::Number ? static_cast<float>(num_) : def; }
  int as_int(int def = 0) const { return type_ == Type::Number ? static_cast<int>(num_) : def; }
  int64_t as_int64(int64_t def = 0) const { return type_ == Type::Number ? static_cast<int64_t>(num_) : def; }
  const std::string& as_string() const;                 // throws if not string
  std::string as_string(const std::string& def) const { return type_ == Type::String ? str_ : def; }

  // Array access
  size_t size() const { return type_ == Type::Array ? arr_.size() : (type_ == Type::Object ? obj_.size() : 0); }
  const std::vector<Json>& items() const { return arr_; }
  std::vector<Json>& items() { return arr_; }
  const Json& operator[](size_t i) const;               // throws if out of range
  Json& operator[](size_t i);
  void push_back(Json v);

  // Object access
  bool contains(const std::string& key) const { return type_ == Type::Object && obj_.count(key) > 0; }
  bool has(const std::string& key) const { return contains(key); }
  const std::map<std::string, Json>& members() const { return obj_; }
  std::map<std::string, Json>& members() { return obj_; }
  // Object keys in insertion order (parsed input order / first-assignment order).
  const std::vector<std::string>& key_order() const { return order_; }
  const Json& at(const std::string& key) const;         // throws std::out_of_range
  const Json& operator[](const std::string& key) const; // throws std::out_of_range
  Json& operator[](const std::string& key);             // creates object entry if missing
  Json& set(const std::string& key, Json v) { (*this)[key] = std::move(v); return *this; }
  Json& push(Json v) { push_back(std::move(v)); return *this; }

  // Helpers with defaults.
  bool get_bool(const std::string& key, bool def = false) const {
    auto it = find(key); return it ? it->as_bool(def) : def;
  }
  double get_number(const std::string& key, double def = 0.0) const {
    auto it = find(key); return it ? it->as_number(def) : def;
  }
  int get_int(const std::string& key, int def = 0) const {
    auto it = find(key); return it ? it->as_int(def) : def;
  }
  int64_t get_int64(const std::string& key, int64_t def = 0) const {
    auto it = find(key); return it ? it->as_int64(def) : def;
  }
  std::string get_string(const std::string& key, const std::string& def = "") const {
    auto it = find(key); return it ? it->as_string(def) : def;
  }
  const Json* find(const std::string& key) const;

  std::string dump(int indent = -1) const;
  bool write_file(const std::string& path, int indent = 2) const;

 private:
  Type type_ = Type::Null;
  bool bool_ = false;
  double num_ = 0.0;
  std::string str_;
  std::vector<Json> arr_;
  std::map<std::string, Json> obj_;
  std::vector<std::string> order_;
};

}  // namespace coffin