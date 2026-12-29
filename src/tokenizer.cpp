// Coffin.cpp -- byte-level BPE tokenizer (HF tokenizer.json) + built-in Qwen ChatML template.
#include "coffin/tokenizer.hpp"
#include "qwen4_pretok.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace coffin {

namespace {

// UTF-8 helpers

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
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

struct DecodedUtf8 {
  std::vector<uint32_t> cps;
  std::vector<std::string> slices;
};

DecodedUtf8 decode_utf8(const std::string& s) {
  DecodedUtf8 d;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp;
    size_t len;
    if (c < 0x80) {
      cp = c; len = 1;
    } else if ((c >> 5) == 0x6) {
      cp = c & 0x1F; len = 2;
    } else if ((c >> 4) == 0xE) {
      cp = c & 0x0F; len = 3;
    } else {
      cp = c & 0x07; len = 4;
    }
    for (size_t k = 1; k < len && i + k < s.size(); ++k) {
      cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    }
    d.slices.push_back(s.substr(i, len));
    d.cps.push_back(cp);
    i += len;
  }
  return d;
}

// GPT-2 byte-level byte map

struct ByteMap {
  std::vector<std::string> enc;                    // byte -> utf8 (one codepoint)
  std::unordered_map<std::string, int> dec;        // utf8 slice -> byte
};

const ByteMap& byte_map() {
  static ByteMap m = [] {
    ByteMap m;
    std::vector<int> bs;
    for (int x = 33; x < 127; ++x) bs.push_back(x);
    for (int x = 161; x < 173; ++x) bs.push_back(x);
    for (int x = 174; x < 256; ++x) bs.push_back(x);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    m.enc.resize(256);
    for (size_t i = 0; i < bs.size(); ++i) {
      std::string cp;
      append_utf8(cp, static_cast<uint32_t>(cs[i]));
      m.enc[bs[i]] = cp;
      m.dec[cp] = bs[i];
    }
    return m;
  }();
  return m;
}

// classification / pre-tokenization (Qwen4 regex, Unicode-property exact)

bool file_exists(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return f.good();
}

std::string read_text_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return "";
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string config_token(const Json& v) {
  if (v.is_string()) return v.as_string();
  if (v.is_object()) return v.get_string("content", "");
  return "";
}

// Split a fragment into regex pieces matching the official Qwen4 pat_str.
std::vector<std::string> pretokenize(const std::string& frag) {
  return qwen4::pretokenize(frag);
}

std::vector<std::string> bpe_merge(std::vector<std::string> toks,
                                    const std::unordered_map<std::string, int>& merge_rank) {
  while (toks.size() > 1) {
    int bestRank = std::numeric_limits<int>::max();
    size_t bestIdx = 0;
    for (size_t k = 0; k + 1 < toks.size(); ++k) {
      std::string key = toks[k] + "\x1f" + toks[k + 1];
      auto it = merge_rank.find(key);
      if (it != merge_rank.end() && it->second < bestRank) {
        bestRank = it->second;
        bestIdx = k;
      }
    }
    if (bestRank == std::numeric_limits<int>::max()) break;
    toks[bestIdx] = toks[bestIdx] + toks[bestIdx + 1];
    toks.erase(toks.begin() + static_cast<std::ptrdiff_t>(bestIdx + 1));
  }
  return toks;
}

void emit_token(const std::string& tok,
                const std::unordered_map<std::string, int>& token_to_id,
                std::vector<int>& out) {
  auto it = token_to_id.find(tok);
  if (it != token_to_id.end()) {
    out.push_back(it->second);
    return;
  }
  // fallback: split back to base byte-level tokens
  const ByteMap& bm = byte_map();
  DecodedUtf8 d = decode_utf8(tok);
  for (uint32_t cp : d.cps) {
    std::string cpSlice;
    append_utf8(cpSlice, cp);
    auto dt = bm.dec.find(cpSlice);
    if (dt == bm.dec.end()) continue;
    int byte = dt->second;
    const std::string& baseTok = bm.enc[byte];
    auto bt = token_to_id.find(baseTok);
    if (bt != token_to_id.end()) {
      out.push_back(bt->second);
    } else {
      char hex[8];
      std::snprintf(hex, sizeof(hex), "<0x%02X>", byte);
      auto fb = token_to_id.find(hex);
      if (fb != token_to_id.end()) out.push_back(fb->second);
    }
  }
}

void append_token_bytes(const std::string& tok,
                        const std::unordered_map<std::string, int>& special_tokens,
                        std::string& out) {
  if (special_tokens.count(tok)) {
    out += tok;
    return;
  }
  const ByteMap& bm = byte_map();
  DecodedUtf8 d = decode_utf8(tok);
  for (uint32_t cp : d.cps) {
    std::string cpSlice;
    append_utf8(cpSlice, cp);
    auto dt = bm.dec.find(cpSlice);
    if (dt != bm.dec.end()) {
      out.push_back(static_cast<char>(dt->second));
    }
  }
}

std::string normalize_role(const std::string& role) {
  if (role == "developer") return "system";
  if (role == "function") return "tool";
  if (role == "system" || role == "user" || role == "assistant" || role == "tool") return role;
  return "user";
}

}  // namespace

// construction

Tokenizer Tokenizer::from_json(const Json& j) {
  Tokenizer t;
  const ByteMap& bm = byte_map();
  t.byte_encoder_ = bm.enc;

  if (!j.contains("model")) throw std::runtime_error("tokenizer.json: missing 'model'");
  const Json& model = j["model"];
  if (!model.contains("vocab")) throw std::runtime_error("tokenizer.json: model.vocab missing");

  for (const auto& kv : model["vocab"].members()) {
    const std::string& tok = kv.first;
    int id = kv.second.as_int(-1);
    if (id < 0) continue;
    if (static_cast<size_t>(id) >= t.vocab_.size()) t.vocab_.resize(id + 1, "");
    t.vocab_[id] = tok;
    t.token_to_id_[tok] = id;
  }

  if (model.contains("merges")) {
    for (const Json& mg : model["merges"].items()) {
      // Two on-disk encodings are seen in the wild: legacy "a b" strings and
      // the newer tokenizers format [["a","b"], ...].
      std::string a, b;
      if (mg.is_string()) {
        const std::string m = mg.as_string();
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        a = m.substr(0, sp);
        b = m.substr(sp + 1);
      } else if (mg.is_array() && mg.size() >= 2 && mg[0].is_string() &&
                 mg[1].is_string()) {
        a = mg[0].as_string();
        b = mg[1].as_string();
      } else {
        continue;
      }
      t.merges_.push_back({a, b});
      t.merge_rank_[a + "\x1f" + b] = static_cast<int>(t.merges_.size()) - 1;
    }
  }

  if (j.contains("added_tokens")) {
    for (const Json& at : j["added_tokens"].items()) {
      int id = at.get_int("id", -1);
      std::string content = at.get_string("content", "");
      bool special = at.get_bool("special", true);
      if (id < 0 || content.empty()) continue;
      // Some tokenizers (e.g. Qwen4) list the special tokens only under
      // added_tokens, outside model.vocab.  Register them in the vocab and
      // reverse map too, so eos lookup, decode_token() and is_special_id()
      // see them.
      if (static_cast<size_t>(id) >= t.vocab_.size()) t.vocab_.resize(id + 1, "");
      if (t.vocab_[id].empty()) t.vocab_[id] = content;
      if (t.token_to_id_.find(content) == t.token_to_id_.end()) {
        t.token_to_id_[content] = id;
      }
      t.added_tokens_[id] = content;
      // Only special-flagged added tokens are control tokens; the rest stay
      // ordinary vocabulary (encoded as plain text even when allow_special=true
      // scans the other specials).
      if (special) {
        t.special_tokens_[content] = id;
        t.special_ids_[std::to_string(id)] = true;
      }
    }
  }

  return t;
}

Tokenizer Tokenizer::load(const std::string& path) {
  std::string tokenizerPath;
  std::string dir;
  bool isFile = path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0;
  if (isFile) {
    tokenizerPath = path;
  } else {
    dir = path;
    tokenizerPath = path + "/tokenizer.json";
  }

  Json j = Json::parse_file(tokenizerPath);
  Tokenizer t = from_json(j);

  if (!isFile) {
    std::string cfgPath = dir + "/tokenizer_config.json";
    if (file_exists(cfgPath)) {
      Json cj = Json::parse_file(cfgPath);
      t.chat_template_ = cj.get_string("chat_template", "");

      if (cj.contains("bos_token")) {
        std::string tok = config_token(cj["bos_token"]);
        auto it = t.token_to_id_.find(tok);
        if (it != t.token_to_id_.end()) t.bos_id_ = it->second;
      }
      if (cj.contains("pad_token")) {
        std::string tok = config_token(cj["pad_token"]);
        auto it = t.token_to_id_.find(tok);
        if (it != t.token_to_id_.end()) t.pad_id_ = it->second;
      }
      std::vector<int> cfgEos;
      if (cj.contains("eos_token")) {
        const Json& ev = cj["eos_token"];
        if (ev.is_array()) {
          for (const Json& e : ev.items()) {
            std::string tok = config_token(e);
            auto it = t.token_to_id_.find(tok);
            if (it != t.token_to_id_.end()) cfgEos.push_back(it->second);
          }
        } else {
          std::string tok = config_token(ev);
          auto it = t.token_to_id_.find(tok);
          if (it != t.token_to_id_.end()) cfgEos.push_back(it->second);
        }
      }
      for (int id : cfgEos) {
        if (std::find(t.eos_ids_.begin(), t.eos_ids_.end(), id) == t.eos_ids_.end()) {
          t.eos_ids_.push_back(id);
        }
      }
    }

    // Qwen4 checkpoints ship the chat template as a sidecar chat_template.jinja
    // instead of embedding it in tokenizer_config.json.
    if (t.chat_template_.empty()) {
      const std::string cands[] = {dir + "/chat_template.jinja",
                                   dir + "/tokenizer-compat/chat_template.jinja"};
      for (const std::string& cp : cands) {
        if (!file_exists(cp)) continue;
        t.chat_template_ = read_text_file(cp);
        if (!t.chat_template_.empty()) {
          if (t.chat_template_.find("<think>") != std::string::npos) t.qwen4_template_ = true;
          break;
        }
      }
    }
    // The Qwen4 dialogue family is also identifiable from its config model_type.
    if (!t.qwen4_template_) {
      const std::string cfgModel = dir + "/config.json";
      if (file_exists(cfgModel)) {
        std::string raw = read_text_file(cfgModel);
        if (raw.find("qwen4_moe") != std::string::npos ||
            raw.find("qwen4exp") != std::string::npos) {
          t.qwen4_template_ = true;
        }
      }
    }

    std::string genPath = dir + "/generation_config.json";
    if (file_exists(genPath)) {
      Json gj = Json::parse_file(genPath);
      std::vector<int> genEos;
      if (gj.contains("eos_token_id")) {
        const Json& gv = gj["eos_token_id"];
        if (gv.is_number()) genEos.push_back(gv.as_int());
        else if (gv.is_array()) {
          for (const Json& e : gv.items()) {
            if (e.is_number()) genEos.push_back(e.as_int());
          }
        }
      }
      std::vector<int> merged;
      for (int id : genEos) {
        if (std::find(merged.begin(), merged.end(), id) == merged.end()) merged.push_back(id);
      }
      for (int id : t.eos_ids_) {
        if (std::find(merged.begin(), merged.end(), id) == merged.end()) merged.push_back(id);
      }
      t.eos_ids_ = merged;
    }
  }

  if (t.eos_ids_.empty()) {
    for (const char* fallback : {"<|im_end|>", "<|endoftext|>"}) {
      auto it = t.token_to_id_.find(fallback);
      if (it != t.token_to_id_.end()) {
        t.eos_ids_.push_back(it->second);
        break;
      }
    }
  }
  if (!t.eos_ids_.empty()) t.eos_id_ = t.eos_ids_.front();
  return t;
}

// encoding

std::vector<int> Tokenizer::encode(const std::string& text, bool add_special,
                                    bool allow_special) const {
  std::vector<int> out;
  if (add_special && bos_id_ >= 0) out.push_back(bos_id_);

  size_t i = 0;
  while (i < text.size()) {
    if (allow_special) {
      std::string hit;
      for (const auto& kv : special_tokens_) {
        const std::string& tok = kv.first;
        if (text.compare(i, tok.size(), tok) == 0 && tok.size() > hit.size()) hit = tok;
      }
      if (!hit.empty()) {
        out.push_back(special_tokens_.at(hit));
        i += hit.size();
        continue;
      }
    }
    size_t j = i;
    if (allow_special) {
      while (j < text.size()) {
        bool sp = false;
        for (const auto& kv : special_tokens_) {
          if (text.compare(j, kv.first.size(), kv.first) == 0) { sp = true; break; }
        }
        if (sp) break;
        ++j;
      }
    } else {
      // Treat the whole fragment as ordinary data: never split out a special
      // token literal (prevent data-driven control-token injection).
      j = text.size();
    }
    std::string frag = text.substr(i, j - i);
    std::vector<std::string> chunks = pretokenize(frag);
    for (const std::string& chunk : chunks) {
      if (chunk.empty()) continue;
      std::vector<std::string> toks;
      for (unsigned char b : chunk) toks.push_back(byte_encoder_[b]);
      for (const std::string& tok : bpe_merge(toks, merge_rank_)) emit_token(tok, token_to_id_, out);
    }
    i = j;
  }

  if (add_special && eos_id_ >= 0) out.push_back(eos_id_);
  return out;
}

// decoding

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) {
    if (id < 0) continue;
    std::string tok;
    if (static_cast<size_t>(id) < vocab_.size()) tok = vocab_[id];
    auto at = added_tokens_.find(id);
    if (tok.empty() && at != added_tokens_.end()) tok = at->second;
    if (tok.empty()) continue;
    if (skip_special && special_tokens_.count(tok)) continue;
    append_token_bytes(tok, special_tokens_, out);
  }
  return out;
}

std::string Tokenizer::decode_token(int id) const {
  if (id < 0) return "";
  if (static_cast<size_t>(id) < vocab_.size() && !vocab_[id].empty()) return vocab_[id];
  auto it = added_tokens_.find(id);
  return it == added_tokens_.end() ? "" : it->second;
}

// lookups

int Tokenizer::token_to_id(const std::string& token) const {
  auto it = token_to_id_.find(token);
  return it == token_to_id_.end() ? -1 : it->second;
}

std::string Tokenizer::id_to_token(int id) const {
  if (id < 0) return "";
  if (static_cast<size_t>(id) < vocab_.size() && !vocab_[id].empty()) return vocab_[id];
  auto it = added_tokens_.find(id);
  return it == added_tokens_.end() ? "" : it->second;
}

int Tokenizer::eos_id() const { return eos_id_; }
int Tokenizer::im_start_id() const { return token_to_id("<|im_start|>"); }
int Tokenizer::im_end_id() const { return token_to_id("<|im_end|>"); }

bool Tokenizer::is_special_id(int id) const {
  std::string tok = decode_token(id);
  return !tok.empty() && special_tokens_.count(tok) > 0;
}

// chat template

namespace {

struct TemplateSeg {
  std::string text;
  bool allow_special = true;
};

std::string trim_copy(std::string s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string py_quote(const std::string& s) { return Json(s).dump(); }

std::string py_scalar_dump(const Json& v) {
  switch (v.type()) {
    case Json::Type::Null: return "null";
    case Json::Type::Bool: return v.as_bool() ? "true" : "false";
    case Json::Type::String: return py_quote(v.as_string());
    case Json::Type::Number: {
      double n = v.as_number();
      if (n == static_cast<double>(static_cast<long long>(n)) &&
          std::fabs(n) < 9.0e15) {
        return std::to_string(static_cast<long long>(n));
      }
      char buf[48];
      std::snprintf(buf, sizeof(buf), "%.17g", n);
      return buf;
    }
    default: return "";
  }
}

std::string py_dump(const Json& v);

std::string py_dump_object(const Json& v) {
  if (v.size() == 0) return "{}";
  std::vector<std::string> keys = v.key_order();
  if (keys.size() != v.size()) {
    keys.clear();
    for (const auto& kv : v.members()) keys.push_back(kv.first);
  }
  std::string out = "{";
  bool first = true;
  for (const std::string& k : keys) {
    if (!first) out += ", ";
    first = false;
    out += py_quote(k);
    out += ": ";
    out += py_dump(v.at(k));
  }
  out += "}";
  return out;
}

std::string py_dump(const Json& v) {
  if (v.is_array()) {
    std::string out = "[";
    bool first = true;
    for (const Json& it : v.items()) {
      if (!first) out += ", ";
      first = false;
      out += py_dump(it);
    }
    out += "]";
    return out;
  }
  if (v.is_object()) return py_dump_object(v);
  return py_scalar_dump(v);
}

Json normalize_tool_spec(const Json& t) {
  if (!t.is_object()) throw std::invalid_argument("qwen4 template: unsupported tool spec");
  if (t.get_string("type", "") == "function" && t.contains("function")) return t;
  Json out = Json::object();
  if (t.contains("function")) {
    out["type"] = "function";
    out["function"] = t.at("function");
  } else {
    out["type"] = "function";
    out["function"] = t;
  }
  return out;
}

std::string argument_value_text(const Json& v) {
  if (v.is_string()) return v.as_string();
  return py_dump(v);
}

std::vector<std::pair<std::string, std::string>> normalize_arguments(
    const std::string& arguments) {
  std::vector<std::pair<std::string, std::string>> pairs;
  std::string s = trim_copy(arguments);
  if (s.empty()) return pairs;
  Json parsed;
  try {
    parsed = Json::parse(s);
  } catch (const std::exception&) {
    throw std::invalid_argument("qwen4 template: tool arguments not valid JSON");
  }
  auto append_obj_pairs = [&](const Json& obj) {
    for (const std::string& key : obj.key_order()) {
      pairs.emplace_back(key, argument_value_text(obj.at(key)));
    }
  };
  if (parsed.is_object()) {
    append_obj_pairs(parsed);
    return pairs;
  }
  if (parsed.is_array()) {
    for (const Json& item : parsed.items()) {
      if (!item.is_object())
        throw std::invalid_argument("qwen4 template: list argument element must be object");
      append_obj_pairs(item);
    }
    return pairs;
  }
  throw std::invalid_argument("qwen4 template: unsupported tool arguments type");
}

std::string resolve_effort(bool enable_thinking, const std::string& reasoning_effort) {
  const std::string& raw = reasoning_effort;
  if (!raw.empty() && raw != "xhigh" && raw != "high" && raw != "low" && raw != "off") {
    throw std::invalid_argument("qwen4 template: unsupported reasoning_effort " + raw);
  }
  if (enable_thinking) {
    if (raw == "off")
      throw std::invalid_argument(
          "qwen4 template: enable_thinking=true conflicts with reasoning_effort=off");
    return raw.empty() ? "high" : raw;
  }
  if (!raw.empty() && raw != "off")
    throw std::invalid_argument(
        "qwen4 template: enable_thinking=false conflicts with reasoning_effort=" + raw);
  return "off";
}
std::vector<ChatMessage> normalize_template_messages(
    const std::vector<ChatMessage>& messages, bool preserve_thinking) {
  std::vector<ChatMessage> msgs = messages;
  for (ChatMessage& m : msgs) {
    if (m.role == "developer") m.role = "system";
    if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool")
      throw std::invalid_argument("qwen4 template: unsupported message role " + m.role);
  }
  if (!preserve_thinking) {
    int last_user = -1;
    for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
      if (msgs[i].role == "user") { last_user = i; break; }
    }
    if (last_user >= 0) {
      for (int i = 0; i < last_user; ++i) {
        if (msgs[i].role == "assistant") msgs[i].reasoning_content.clear();
      }
    }
  }

  std::vector<ChatMessage> out;
  std::map<std::string, int> id_index;
  size_t i = 0;
  while (i < msgs.size()) {
    if (msgs[i].role == "assistant") {
      id_index.clear();
      int pos = 0;
      for (const ToolCall& c : msgs[i].tool_calls) {
        ++pos;
        if (c.id.empty()) continue;
        if (id_index.find(c.id) == id_index.end()) id_index[c.id] = pos;
      }
      out.push_back(msgs[i++]);
      continue;
    }
    if (msgs[i].role != "tool") {
      out.push_back(msgs[i++]);
      continue;
    }
    std::vector<ChatMessage> run;
    bool unresolved = false;
    std::vector<std::pair<int, ChatMessage>> keyed;
    int off = 0;
    while (i < msgs.size() && msgs[i].role == "tool") {
      const ChatMessage& tm = msgs[i];
      auto it = tm.tool_call_id.empty() ? id_index.end() : id_index.find(tm.tool_call_id);
      if (it == id_index.end()) {
        unresolved = true;
      } else {
        keyed.emplace_back(it->second * 100000 + off, tm);
      }
      run.push_back(tm);
      ++off;
      ++i;
    }
    if (unresolved) {
      out.insert(out.end(), run.begin(), run.end());
    } else {
      std::stable_sort(keyed.begin(), keyed.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& kv : keyed) out.push_back(kv.second);
    }
  }
  return out;
}

bool splittable_media(const std::string& content, size_t pos, size_t* len) {
  static const char* kMedia[] = {
      "<|vision_start|><|image_pad|><|vision_end|>",
      "<|vision_start|><|video_pad|><|vision_end|>",
      "<|audio_start|><|audio_pad|><|audio_end|>"};
  for (const char* m : kMedia) {
    size_t n = std::strlen(m);
    if (content.compare(pos, n, m) == 0) {
      *len = n;
      return true;
    }
  }
  return false;
}

}  // namespace
RenderedChat Tokenizer::render_chat_template(const std::vector<ChatMessage>& messages,
                                             bool add_generation_prompt,
                                             bool enable_thinking,
                                             const std::vector<Json>& tools,
                                             const std::string& reasoning_effort,
                                             bool preserve_thinking) const {
  RenderedChat result;
  if (!qwen4_template_) {
    result.text = apply_chat_template(messages, add_generation_prompt, enable_thinking,
                                      tools, reasoning_effort, preserve_thinking);
    result.token_ids = encode(result.text, false, true);
    return result;
  }

  const std::string effort = resolve_effort(enable_thinking, reasoning_effort);
  std::vector<ChatMessage> msgs = normalize_template_messages(messages, preserve_thinking);

  std::vector<TemplateSeg> segs;
  auto sp = [&](const std::string& s) {
    if (!s.empty()) segs.push_back({s, true});
  };
  auto dt = [&](const std::string& s) {
    if (!s.empty()) segs.push_back({s, false});
  };
  auto dt_content = [&](const std::string& content) {
    size_t i = 0;
    while (i < content.size()) {
      size_t len = 0;
      if (splittable_media(content, i, &len)) {
        sp(content.substr(i, len));
        i += len;
        continue;
      }
      size_t j = i + 1;
      while (j < content.size() && !splittable_media(content, j, &len)) ++j;
      dt(content.substr(i, j - i));
      i = j;
    }
  };

  sp("<|im_start|>system\n");
  dt("Reasoning effort is set to " + effort + ".");
  if (!tools.empty()) {
    sp("\n\n");
    sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const Json& t : tools) {
      dt(py_dump(normalize_tool_spec(t)));
      sp("\n");
    }
    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp("<tool_call>\n");
    dt("<function={function-name}>\n<parameter={parameter-name}>\n"
       "{parameter-value}\n</" "parameter>\n</" "function>\n");
    sp("</" "tool_call>");
  }
  sp("<|im_end|>\n");

  for (const ChatMessage& m : msgs) {
    if (m.role == "system") {
      sp("<|im_start|>system\n");
      dt_content(m.content);
      sp("<|im_end|>\n");
    } else if (m.role == "user") {
      sp("<|im_start|>user\n");
      dt_content(m.content);
      sp("<|im_end|>\n");
    } else if (m.role == "assistant") {
      sp("<|im_start|>assistant\n");
      sp("<think>");
      dt(trim_copy(m.reasoning_content));
      sp("</" "think>");
      dt(trim_copy(m.content));
      for (const ToolCall& c : m.tool_calls) {
        sp("<tool_call>\n");
        std::string body = "<function=" + c.name + ">\n";
        auto pairs = normalize_arguments(c.arguments);
        for (const auto& kv : pairs) {
          body += "<parameter=" + kv.first + ">\n" + kv.second +
                  "\n</" "parameter>\n";
        }
        body += "</" "function>\n";
        dt(body);
        sp("</" "tool_call>");
      }
      sp("<|im_end|>");
      sp("\n");
    } else if (m.role == "tool") {
      sp("<|im_start|>tool\n");
      dt_content(m.content);
      sp("\n<|im_end|>\n");
    }
  }

  if (add_generation_prompt) {
    sp("<|im_start|>assistant\n");
    sp("<think>");
    if (effort == "off") sp("</" "think>");
  }

  for (const TemplateSeg& s : segs) {
    result.text += s.text;
    std::vector<int> part = encode(s.text, false, s.allow_special);
    result.token_ids.insert(result.token_ids.end(), part.begin(), part.end());
  }
  return result;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking,
                                            const std::vector<Json>& tools,
                                            const std::string& reasoning_effort,
                                            bool preserve_thinking) const {
  if (qwen4_template_) {
    return render_chat_template(messages, add_generation_prompt, enable_thinking,
                                tools, reasoning_effort, preserve_thinking).text;
  }
  std::string toolsBlock;
  if (!tools.empty()) {
    Json arr = Json::array();
    for (const Json& t : tools) arr.push_back(t);
    toolsBlock = arr.dump();
  }

  bool hasSystem = false;
  for (const ChatMessage& m : messages) {
    if (normalize_role(m.role) == "system") { hasSystem = true; break; }
  }

  std::string out;
  if (!toolsBlock.empty() && !hasSystem) {
    out += "<|im_start|>system\n";
    out += "Tools:\n";
    out += toolsBlock;
    out += "<|im_end|>\n";
  }
  for (const ChatMessage& m : messages) {
    std::string role = normalize_role(m.role);
    std::string content = m.content;

    if (role == "system" && !toolsBlock.empty()) {
      if (content.empty()) content = "Tools:\n" + toolsBlock;
      else content = "Tools:\n" + toolsBlock + "\n\n" + content;
    }

    out += "<|im_start|>";
    out += role;
    out += "\n";

    if (role == "assistant") {
      if (!m.reasoning_content.empty()) {
        out += "<think>\n";
        out += m.reasoning_content;
        out += "\n</" "think>\n";
      }
      if (!m.tool_calls.empty()) {
        out += "<tool_call>\n";
        for (const ToolCall& c : m.tool_calls) {
          Json fn = Json::object();
          fn["name"] = c.name;
          Json args;
          try {
            args = Json::parse(c.arguments);
          } catch (...) {
            args = Json(c.arguments);
          }
          fn["arguments"] = args;
          Json call = Json::object();
          call["id"] = c.id;
          call["type"] = "function";
          call["function"] = fn;
          out += call.dump();
          out += "\n";
        }
        out += "</" "tool_call>\n";
      }
      out += content;
    } else if (role == "tool") {
      if (!m.name.empty()) {
        out += m.name;
        out += ": ";
      }
      out += content;
    } else {
      out += content;
    }

    out += "<|im_end|>\n";
  }

  if (add_generation_prompt) {
    out += "<|im_start|>assistant\n";
    if (enable_thinking) out += "<think>\n";
  }
  return out;
}

}  // namespace coffin