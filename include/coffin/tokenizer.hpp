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

// Result of rendering a chat template: the rendered text plus the control-token
// aware token ids. Control tokens (<|im_start|>/<|im_end|>/<think>/</think>/
// <tool_call>/</tool_call>/...) are emitted as their special ids; data text is
// encoded with allow_special=false so it cannot inject control tokens.
struct RenderedChat {
  std::string text;
  std::vector<int> token_ids;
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

  // `allow_special` controls whether special-token literals are recognized:
  // true  -> scan the text for special-token strings and emit their ids;
  // false -> encode the whole piece as ordinary text (regex + BPE), so data
  //          cannot inject control tokens.
  std::vector<int> encode(const std::string& text, bool add_special = false,
                          bool allow_special = true) const;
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
  // carries no usable template. When the checkpoint's template is the Qwen4
  // "<think>" family (detected from chat_template.jinja / config model_type),
  // renders that format instead, using reasoning_effort ("off" / "low" /
  // "high" / "xhigh"; defaults to "high" when enable_thinking else "off").
  std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                  bool add_generation_prompt = true,
                                  bool enable_thinking = false,
                                  const std::vector<Json>& tools = {},
                                  const std::string& reasoning_effort = "",
                                  bool preserve_thinking = true) const;

  // Token-aware variant of apply_chat_template: renders segments tagged as
  // scaffolding (allow_special) or data (allow_special=false), then concatenates
  // the token ids. Control tokens are emitted directly as special ids; every
  // data segment is encoded with allow_special=false to prevent injection.
  RenderedChat render_chat_template(const std::vector<ChatMessage>& messages,
                                    bool add_generation_prompt = true,
                                    bool enable_thinking = false,
                                    const std::vector<Json>& tools = {},
                                    const std::string& reasoning_effort = "",
                                    bool preserve_thinking = true) const;

  bool uses_qwen4_template() const { return qwen4_template_; }

  bool is_special_id(int id) const;

 private:
  std::vector<std::string> vocab_;                          // id -> token string
  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::pair<std::string, std::string>> merges_; // ranked merge pairs
  std::unordered_map<std::string, int> merge_rank_;         // "a\x1f b" -> rank
  std::map<int, int> id_to_bytes_len_;                      // for raw bytes tokens (optional)
  std::unordered_map<int, std::string> added_tokens_;       // id -> content (non-vocab specials)
  std::unordered_map<std::string, int> special_tokens_;     // content -> id (special flagged)
  std::unordered_map<std::string, bool> special_ids_;       // "id" -> is special (unused)
  std::vector<std::string> byte_encoder_;                   // 256 entries (GPT-2 byte map)
  std::vector<int> eos_ids_;
  int eos_id_ = -1;
  int bos_id_ = -1;
  int pad_id_ = -1;
  bool byte_fallback_ = false;
  std::string chat_template_;  // optional template text (not executed as Jinja)
  bool qwen4_template_ = false;  // checkpoint uses the Qwen4 "<think>" dialogue format
};

}  // namespace coffin