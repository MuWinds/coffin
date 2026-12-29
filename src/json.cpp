#include "coffin/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace coffin {

namespace {

struct Parser {
  const std::string& s;
  size_t i = 0;
  int depth = 0;
  int line = 1;

  explicit Parser(const std::string& text) : s(text) {}

  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("JSON parse error at line " + std::to_string(line) + ": " + msg);
  }
  void skip_ws() {
    while (i < s.size()) {
      char c = s[i];
      if (c == '\n') { ++line; ++i; }
      else if (c == ' ' || c == '\t' || c == '\r') { ++i; }
      else break;
    }
  }
  char peek() { return i < s.size() ? s[i] : '\0'; }
  char get() {
    if (i >= s.size()) fail("unexpected end of input");
    char c = s[i++];
    if (c == '\n') ++line;
    return c;
  }
  void expect(char c) {
    if (get() != c) fail(std::string("expected '") + c + "'");
  }

  Json parse_value() {
    if (++depth > 512) fail("nesting too deep");
    skip_ws();
    char c = peek();
    Json v;
    if (c == '{') v = parse_object();
    else if (c == '[') v = parse_array();
    else if (c == '"') v = Json(parse_string());
    else if (c == 't') { parse_literal("true"); v = Json(true); }
    else if (c == 'f') { parse_literal("false"); v = Json(false); }
    else if (c == 'n') { parse_literal("null"); v = Json(); }
    else if (c == '-' || (c >= '0' && c <= '9')) v = Json(parse_number());
    else fail(std::string("unexpected character '") + c + "'");
    --depth;
    return v;
  }

  void parse_literal(const char* lit) {
    size_t n = std::strlen(lit);
    if (s.compare(i, n, lit) != 0) fail(std::string("invalid literal, expected ") + lit);
    i += n;
  }

  Json parse_object() {
    expect('{');
    Json obj = Json::object();
    skip_ws();
    if (peek() == '}') { get(); return obj; }
    while (true) {
      skip_ws();
      if (peek() != '"') fail("expected string key");
      std::string key = parse_string();
      skip_ws();
      expect(':');
      obj[key] = parse_value();
      skip_ws();
      char c = get();
      if (c == '}') break;
      if (c != ',') fail("expected ',' or '}'");
    }
    return obj;
  }

  Json parse_array() {
    expect('[');
    Json arr = Json::array();
    skip_ws();
    if (peek() == ']') { get(); return arr; }
    while (true) {
      arr.push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']') break;
      if (c != ',') fail("expected ',' or ']'");
    }
    return arr;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  uint32_t parse_hex4() {
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = get();
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else fail("invalid \\u escape");
    }
    return v;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      char c = get();
      if (c == '"') break;
      if (c == '\\') {
        char e = get();
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
              i += 2;
              uint32_t lo = parse_hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                append_utf8(out, 0xFFFD);
                cp = lo;
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: fail("invalid escape");
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20) fail("unescaped control character in string");
        out.push_back(c);
      }
    }
    return out;
  }

  double parse_number() {
    size_t start = i;
    if (peek() == '-') ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i < s.size() && s[i] == '.') {
      ++i;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    std::string tok = s.substr(start, i - start);
    if (tok.empty() || tok == "-") fail("invalid number");
    char* endp = nullptr;
    double v = std::strtod(tok.c_str(), &endp);
    if (!endp || *endp != '\0') fail("invalid number " + tok);
    return v;
  }
};

std::string escape_string(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 2);
  out.push_back('"');
  for (unsigned char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

void dump_value(const Json& v, std::string& out, int indent, int depth) {
  auto newline = [&](int d) {
    if (indent >= 0) {
      out.push_back('\n');
      out.append(static_cast<size_t>(indent * d), ' ');
    }
  };
  switch (v.type()) {
    case Json::Type::Null: out += "null"; break;
    case Json::Type::Bool: out += v.as_bool() ? "true" : "false"; break;
    case Json::Type::Number: {
      double n = v.as_number();
      if (std::isnan(n) || std::isinf(n)) { out += "null"; break; }
      if (n == std::floor(n) && std::fabs(n) < 9.0e15) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(n));
        out += buf;
      } else {
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%.17g", n);
        out += buf;
      }
      break;
    }
    case Json::Type::String: out += escape_string(v.as_string()); break;
    case Json::Type::Array: {
      const auto& items = v.items();
      if (items.empty()) { out += "[]"; break; }
      out.push_back('[');
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        newline(depth + 1);
        dump_value(items[i], out, indent, depth + 1);
      }
      newline(depth);
      out.push_back(']');
      break;
    }
    case Json::Type::Object: {
      const auto& m = v.members();
      if (m.empty()) { out += "{}"; break; }
      out.push_back('{');
      bool first = true;
      for (const auto& kv : m) {
        if (!first) out.push_back(',');
        first = false;
        newline(depth + 1);
        out += escape_string(kv.first);
        out.push_back(':');
        if (indent >= 0) out.push_back(' ');
        dump_value(kv.second, out, indent, depth + 1);
      }
      newline(depth);
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

Json Json::array() {
  Json j;
  j.type_ = Type::Array;
  return j;
}

Json Json::object() {
  Json j;
  j.type_ = Type::Object;
  return j;
}

Json Json::parse(const std::string& text) {
  Parser p(text);
  Json v = p.parse_value();
  p.skip_ws();
  if (p.i != text.size()) p.fail("trailing characters after JSON value");
  return v;
}

Json Json::parse_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open JSON file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  try {
    return parse(ss.str());
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

const std::string& Json::as_string() const {
  if (type_ != Type::String) throw std::runtime_error("JSON value is not a string");
  return str_;
}

const Json& Json::operator[](size_t i) const {
  if (type_ != Type::Array || i >= arr_.size())
    throw std::out_of_range("JSON array index out of range");
  return arr_[i];
}

Json& Json::operator[](size_t i) {
  if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array");
  if (i >= arr_.size()) arr_.resize(i + 1);
  return arr_[i];
}

void Json::push_back(Json v) {
  if (type_ == Type::Null) type_ = Type::Array;
  if (type_ != Type::Array) throw std::runtime_error("JSON value is not an array");
  arr_.push_back(std::move(v));
}

const Json* Json::find(const std::string& key) const {
  if (type_ != Type::Object) return nullptr;
  auto it = obj_.find(key);
  return it == obj_.end() ? nullptr : &it->second;
}

const Json& Json::at(const std::string& key) const {
  const Json* p = find(key);
  if (!p) throw std::out_of_range("JSON object has no key: " + key);
  return *p;
}

const Json& Json::operator[](const std::string& key) const { return at(key); }

Json& Json::operator[](const std::string& key) {
  if (type_ == Type::Null) type_ = Type::Object;
  if (type_ != Type::Object) throw std::runtime_error("JSON value is not an object");
  auto it = obj_.find(key);
  if (it == obj_.end()) {
    order_.push_back(key);
    return obj_[key];
  }
  return it->second;
}

std::string Json::dump(int indent) const {
  std::string out;
  dump_value(*this, out, indent, 0);
  return out;
}

bool Json::write_file(const std::string& path, int indent) const {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << dump(indent) << "\n";
  return static_cast<bool>(f);
}

}  // namespace coffin