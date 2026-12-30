// Coffin.cpp -- OpenAI chat-completions request/response model + output parsing.
#pragma once

#include "coffin/json.hpp"
#include "coffin/tokenizer.hpp"

#include <string>
#include <vector>

namespace coffin {

// 图像与请求限额（对齐 Python serving 默认值）。
struct ServerLimits {
  int max_images = 4;
  int max_image_bytes = 8 * 1024 * 1024;
  int max_image_total_bytes = 16 * 1024 * 1024;
  int max_decode_pixels = 16 * 1024 * 1024;
  int image_min_pixels = 65536;
  int image_max_pixels = 1048576;
};

struct ChatCompletionRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  int max_tokens = 1024;
  bool stream = false;
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;
  double presence_penalty = 0.0;
  double frequency_penalty = 0.0;
  double repetition_penalty = 1.0;
  int no_repeat_ngram_size = 0;
  bool ignore_eos = false;
  bool enable_thinking = false;
  // "", "off" | "low" | "xhigh" | "high" (Qwen4 template). Empty -> resolved from
  // enable_thinking: thinking -> "high", non-thinking -> "off".
  std::string reasoning_effort;
  // Keep the reasoning segment in the rendered prompt (Qwen4 preserve_thinking).
  bool preserve_thinking = true;
  double min_p = 0.0;  // vLLM min-p nucleus floor; 0 = disabled
  std::vector<Json> tools;  // raw OpenAI tool definitions (function calling)
  std::string tool_choice;
  std::vector<std::string> stop;            // 停止序列（本构建预留）
  bool parallel_tool_calls = true;
  bool include_usage = false;
  std::string opener;                      // 工具选择器强制的开标记（tool_prefix）

  static ChatCompletionRequest from_json(const Json& body);
};

// 一张已解码的图像：base64 载荷与归一化媒体类型。
struct ImagePart {
  std::string b64;
  std::string mime;
};

// 归一化后的请求：消息文本、抽出的图像、错误信息（非空即拒绝）。
struct ParsedRequest {
  std::vector<ChatMessage> messages;
  std::vector<ImagePart> images;
  std::string error;
};

// 解析并归一化请求：角色映射、content parts 拆分、图像校验与限额、工具选择器与
// 遗留 ``functions`` / ``function_call`` 映射。``error`` 非空时 ``messages`` / ``images`` 无效。
ParsedRequest parse_request(const Json& body, const ServerLimits& limits);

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

// 流式答案过滤器：把增量 token 文本路由到推理段或答案段，并扣住跨片段拆开的标记。
struct StreamEvent {
  std::string reasoning;  // 本轮新增的推理文本
  std::string content;    // 本轮新增的答案文本
};

class AnswerFilter {
 public:
  explicit AnswerFilter(bool prompt_opens_think = false);

  // 推入一段原始生成文本；返回本轮可对外发出的片段（不完整的标记被扣住）。
  StreamEvent push(const std::string& text);
  // 生成结束：把剩余缓冲冲刷出来；不完整的工具/推理标记不再扣住。
  StreamEvent finish();

 private:
  bool in_think_;
  std::string pending_;  // 尚未判定归属的缓冲（含被扣住的片段）
};

// 工具选择器解析结果：有效工具集、强制开标记（``tool_prefix``）。
struct ToolPlan {
  std::vector<Json> tools;
  std::string opener;
};
ToolPlan plan_tools(const Json& body);

// OpenAI-compatible JSON builders. `id` is e.g. "chatcmpl-<hex>".
Json make_chat_completion(const std::string& id, const std::string& model,
                          const ParsedOutput& out, const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens, int reasoning_tokens = 0,
                          int cached_tokens = -1);
Json make_chat_completion_chunk(const std::string& id, const std::string& model,
                                const Json& delta, const std::string* finish_reason = nullptr);
Json make_usage(int prompt_tokens, int completion_tokens, int total_tokens,
                int reasoning_tokens = 0, int cached_tokens = -1);
Json make_error_response(const std::string& message, const std::string& type = "invalid_request_error");
std::string random_id(const std::string& prefix, int nbytes = 12);

}  // namespace coffin
