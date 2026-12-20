// Coffin.cpp -- byte-level BPE tokenizer (HF tokenizer.json) + built-in Qwen ChatML template.
#include "coffin/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace coffin {

namespace {

// ---------- UTF-8 helpers ----------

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

// ---------- GPT-2 byte-level byte map ----------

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

// ---------- classification ----------

bool is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

bool is_letter(uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
  if (cp < 128) return false;
  if (cp >= 0x3040 && cp <= 0x30FF) return true;  // kana
  if (cp >= 0x3400 && cp <= 0x4DBF) return true;  // CJK ext A
  if (cp >= 0x4E00 && cp <= 0x9FFF) return true;  // CJK unified
  if (cp >= 0xF900 && cp <= 0xFAFF) return true;  // CJK compat
  if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
  if (cp >= 0x3000 && cp <= 0x303F) return true;  // CJK punctuation
  if (cp >= 0xFF00 && cp <= 0xFFEF) return true;  // fullwidth
  if (cp >= 0x80 && cp < 0x100) return true;    // Latin-1 letters
  return true;                                     // other non-ASCII (emoji etc.)
}

bool is_space(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}

char category(uint32_t cp) {
  if (is_space(cp)) return 'w';
  if (is_digit(cp)) return 'd';
  if (is_letter(cp)) return 'l';
  return 's';
}

bool file_exists(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return f.good();
}

std::string config_token(const Json& v) {
  if (v.is_string()) return v.as_string();
  if (v.is_object()) return v.get_string("content", "");
  return "";
}

// ---------- pre-tokenization (GPT-2 approximation) ----------

std::vector<std::string> pretokenize(const std::string& frag) {
  DecodedUtf8 d = decode_utf8(frag);
  std::vector<std::string> chunks;
  size_t i = 0, n = d.cps.size();

  static const char* kContractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};

  while (i < n) {
    if (d.cps[i] == '\'') {
      bool hit = false;
      for (const char* suf : kContractions) {
        size_t len = std::strlen(suf);
        if (i + len <= n) {
          std::string cand;
          for (size_t k = 0; k < len; ++k) cand += d.slices[i + k];
          if (cand == suf) {
            std::string chunk;
            for (size_t k = 0; k < len; ++k) chunk += d.slices[i + k];
            chunks.push_back(chunk);
            i += len;
            hit = true;
            break;
          }
        }
      }
      if (hit) continue;
    }

    if (d.cps[i] != ' ' && is_space(d.cps[i])) {
      std::string sp;
      while (i < n && d.cps[i] != ' ' && is_space(d.cps[i])) {
        sp += d.slices[i];
        ++i;
      }
      chunks.push_back(sp);
      continue;
    }

    std::string chunk;
    while (i < n && d.cps[i] == ' ') {
      chunk += d.slices[i];
      ++i;
    }
    if (i >= n) {
      if (!chunk.empty()) chunks.push_back(chunk);
      break;
    }
    char target = category(d.cps[i]);
    while (i < n && category(d.cps[i]) == target) {
      chunk += d.slices[i];
      ++i;
    }
    chunks.push_back(chunk);
  }
  return chunks;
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

// ---------- construction ----------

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
      t.added_tokens_[id] = content;
      t.special_tokens_[content] = id;
      if (special) t.special_ids_[std::to_string(id)] = true;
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

// ---------- encoding ----------

std::vector<int> Tokenizer::encode(const std::string& text, bool add_special) const {
  std::vector<int> out;
  if (add_special && bos_id_ >= 0) out.push_back(bos_id_);

  size_t i = 0;
  while (i < text.size()) {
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
    size_t j = i;
    while (j < text.size()) {
      bool sp = false;
      for (const auto& kv : special_tokens_) {
        if (text.compare(j, kv.first.size(), kv.first) == 0) { sp = true; break; }
      }
      if (sp) break;
      ++j;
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

// ---------- decoding ----------

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) continue;
    const std::string& tok = vocab_[id];
    if (skip_special && special_tokens_.count(tok)) continue;
    append_token_bytes(tok, special_tokens_, out);
  }
  return out;
}

std::string Tokenizer::decode_token(int id) const {
  if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
  return vocab_[id];
}

// ---------- lookups ----------

int Tokenizer::token_to_id(const std::string& token) const {
  auto it = token_to_id_.find(token);
  return it == token_to_id_.end() ? -1 : it->second;
}

std::string Tokenizer::id_to_token(int id) const {
  if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
  return vocab_[id];
}

int Tokenizer::eos_id() const { return eos_id_; }
int Tokenizer::im_start_id() const { return token_to_id("<|im_start|>"); }
int Tokenizer::im_end_id() const { return token_to_id("<|im_end|>"); }

bool Tokenizer::is_special_id(int id) const {
  if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return false;
  return special_tokens_.count(vocab_[id]) > 0;
}

// ---------- chat template ----------

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                            bool add_generation_prompt,
                                            bool enable_thinking,
                                            const std::vector<Json>& tools) const {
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
        out += "\n</think>\n";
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
        out += "</tool_call>\n";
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
