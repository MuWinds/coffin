// Coffin.cpp -- chat message types, BPE tokenizer, chat template.
#pragma once

#include "coffin/json.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace coffin {

struct ToolCall {
  std::string id;
  std::string type = "function";
  std::string name;
  std::string arguments;  // JSON string (object)
};

struct ChatMessage {
  std::string role;  // "system" | "user" | "assistant" | "tool" | "developer"
  std::string content;
  std::string reasoning_content;
  std::string name;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
};

// Byte-level BPE tokenizer loaded from a HuggingFace tokenizer.json (optionally
// with tokenizer_config.json next to it for special tokens / chat template).
class Tokenizer {
 public:
  Tokenizer() = default;

  // `path` may be a model directory or a tokenizer.json file.
  static Tokenizer load(const std::string& path);
  static Tokenizer from_json(const Json& tokenizer_json);

  int vocab_size() const { return static_cast<int>(vocab_.size()); }

  std::vector<int> encode(const std::string& text, bool add_special = false) const;
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  std::string decode_token(int id) const;

  int token_to_id(const std::string& token) const;  // -1 if unknown
  std::string id_to_token(int id) const;            // "" if unknown
  int eos_id() const;
  int bos_id() const { return bos_id_; }
  int pad_id() const { return pad_id_; }
  const std::vector<int>& eos_ids() const { return eos_ids_; }
  int im_start_id() const;
  int im_end_id() const;

  // Renders the Qwen ChatML chat template (honours enable_thinking and a minimal
  // tools rendering). Falls back to the built-in template when tokenizer_config
  // carries no usable template.
  std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                  bool add_generation_prompt = true,
                                  bool enable_thinking = false,
                                  const std::vector<Json>& tools = {}) const;

  bool is_special_id(int id) const;

 private:
  std::vector<std::string> vocab_;                          // id -> token string
  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::pair<std::string, std::string>> merges_; // ranked merge pairs
  std::unordered_map<std::string, int> merge_rank_;         // "a\x1f b" -> rank
  std::map<int, int> id_to_bytes_len_;                      // for raw bytes tokens (optional)
  std::unordered_map<int, std::string> added_tokens_;       // id -> content
  std::unordered_map<std::string, int> special_tokens_;     // content -> id
  std::unordered_map<std::string, bool> special_ids_;       // "id" -> is special (unused)
  std::vector<std::string> byte_encoder_;                   // 256 entries (GPT-2 byte map)
  std::vector<int> eos_ids_;
  int eos_id_ = -1;
  int bos_id_ = -1;
  int pad_id_ = -1;
  bool byte_fallback_ = false;
  std::string chat_template_;  // optional template text (not executed as Jinja)
};

}  // namespace coffin