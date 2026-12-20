// Coffin.cpp -- OpenAI chat-completions request/response model + output parsing.
#pragma once

#include "coffin/json.hpp"
#include "coffin/tokenizer.hpp"

#include <string>
#include <vector>

namespace coffin {

struct ChatCompletionRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  int max_tokens = 1024;
  bool stream = false;
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;
  double presence_penalty = 0.0;
  bool ignore_eos = false;
  bool enable_thinking = false;
  std::vector<Json> tools;  // raw OpenAI tool definitions (function calling)
  std::string tool_choice;

  static ChatCompletionRequest from_json(const Json& body);
};

// Result of parsing raw model output into answer / thinking / tool calls.
struct ParsedOutput {
  std::string content;
  std::string reasoning_content;
  std::vector<ToolCall> tool_calls;
};

// Splits <think>...</think> blocks into reasoning_content and the rest into
// content; recognises <tool_call>{...}</tool_call> blocks as tool calls
// (mirrors utils/chat_protocol.py).
ParsedOutput parse_model_output(const std::string& text,
                                const std::vector<Json>& tools = {});

// OpenAI-compatible JSON builders. `id` is e.g. "chatcmpl-<hex>".
Json make_chat_completion(const std::string& id, const std::string& model,
                          const ParsedOutput& out, const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens);
Json make_chat_completion_chunk(const std::string& id, const std::string& model,
                                const Json& delta, const std::string* finish_reason = nullptr);
Json make_usage(int prompt_tokens, int completion_tokens, int total_tokens);
Json make_error_response(const std::string& message, const std::string& type = "invalid_request_error");
std::string random_id(const std::string& prefix, int nbytes = 12);

}  // namespace coffin