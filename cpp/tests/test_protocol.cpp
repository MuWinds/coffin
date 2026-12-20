#include "test_util.hpp"

#include "coffin/protocol.hpp"

#include <string>
#include <vector>

using namespace coffin;

namespace {

Json make_lookup_tool() {
  Json tool = Json::object();
  Json fn = Json::object();
  fn["name"] = "lookup";
  tool["type"] = "function";
  tool["function"] = fn;
  return tool;
}

std::vector<Json> lookup_tools() {
  std::vector<Json> tools;
  tools.push_back(make_lookup_tool());
  return tools;
}

}  // namespace

TEST(protocol_request_parse_fields) {
  const std::string body = R"({
    "model": "qwen",
    "stream": true,
    "max_completion_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "presence_penalty": 1.5,
    "ignore_eos": true,
    "enable_thinking": true,
    "tool_choice": "auto",
    "tools": [{"type":"function","function":{"name":"lookup","parameters":{"properties":{"city":{"type":"string"}}}}}],
    "messages": [
      {"role":"system","content":"sys"},
      {"role":"user","content":[{"type":"text","text":"Hello"},{"type":"text","text":" world"}]},
      {"role":"assistant","reasoning_content":"hmm","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"北京\"}"}}]},
      {"role":"tool","tool_call_id":"call_1","name":"lookup","content":"r"}
    ]
  })";
  Json j = Json::parse(body);
  ChatCompletionRequest r = ChatCompletionRequest::from_json(j);

  CHECK_EQ(r.model, std::string("qwen"));
  CHECK(r.stream);
  CHECK_EQ(r.max_tokens, 512);
  CHECK_NEAR(r.temperature, 0.7, 1e-9);
  CHECK_NEAR(r.top_p, 0.9, 1e-9);
  CHECK_EQ(r.top_k, 20);
  CHECK_NEAR(r.presence_penalty, 1.5, 1e-9);
  CHECK(r.ignore_eos);
  CHECK(r.enable_thinking);
  CHECK_EQ(r.tool_choice, std::string("auto"));
  CHECK_EQ(r.tools.size(), size_t(1));
  CHECK_EQ(r.messages.size(), size_t(4));

  CHECK_EQ(r.messages[1].content, std::string("Hello world"));
  CHECK_EQ(r.messages[2].reasoning_content, std::string("hmm"));
  CHECK_EQ(r.messages[2].tool_calls.size(), size_t(1));
  CHECK_EQ(r.messages[2].tool_calls[0].name, std::string("lookup"));
  CHECK_EQ(r.messages[2].tool_calls[0].arguments, std::string("{\"city\":\"北京\"}"));
  CHECK_EQ(r.messages[3].name, std::string("lookup"));
  CHECK_EQ(r.messages[3].tool_call_id, std::string("call_1"));
}

TEST(protocol_thinking_flag_variants) {
  CHECK(!ChatCompletionRequest::from_json(Json::parse(R"({"thinking":"off"})")).enable_thinking);
  CHECK(!ChatCompletionRequest::from_json(Json::parse(R"({"chat_template_kwargs":{"enable_thinking":false}})")).enable_thinking);
  CHECK(!ChatCompletionRequest::from_json(Json::parse(R"({"reasoning_effort":"none"})")).enable_thinking);
  CHECK(!ChatCompletionRequest::from_json(Json::parse(R"({"enable_thinking":false})")).enable_thinking);
  CHECK(ChatCompletionRequest::from_json(Json::parse(R"({"reasoning_effort":"high"})")).enable_thinking);
  CHECK(ChatCompletionRequest::from_json(Json::parse(R"({"enable_thinking":true})")).enable_thinking);
}

TEST(protocol_request_max_tokens_fallback) {
  ChatCompletionRequest a = ChatCompletionRequest::from_json(Json::parse(R"({"max_tokens": 128})"));
  CHECK_EQ(a.max_tokens, 128);
  ChatCompletionRequest b = ChatCompletionRequest::from_json(Json::parse(R"({"max_new_tokens": 64})"));
  CHECK_EQ(b.max_tokens, 64);
}

TEST(protocol_parse_plain) {
  ParsedOutput o = parse_model_output("直接回答");
  CHECK_EQ(o.content, std::string("直接回答"));
  CHECK(o.reasoning_content.empty());
  CHECK(o.tool_calls.empty());
}

TEST(protocol_parse_think_block) {
  ParsedOutput o = parse_model_output("<think>想一想</think>答案是 4。");
  CHECK_EQ(o.reasoning_content, std::string("想一想"));
  CHECK_EQ(o.content, std::string("答案是 4。"));
}

TEST(protocol_parse_unclosed_think) {
  ParsedOutput o = parse_model_output("<think>才想到一半");
  CHECK_EQ(o.reasoning_content, std::string("才想到一半"));
  CHECK(o.content.empty());
}

TEST(protocol_parse_tool_call_json) {
  const std::string text =
      "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"city\":\"北京\"}}\n</tool_call>";
  ParsedOutput o = parse_model_output(text, lookup_tools());
  CHECK_EQ(o.tool_calls.size(), size_t(1));
  CHECK_EQ(o.tool_calls[0].name, std::string("lookup"));
  Json args = Json::parse(o.tool_calls[0].arguments);
  CHECK_EQ(args["city"].as_string(), std::string("北京"));
  CHECK(o.content.empty());
}

TEST(protocol_parse_tool_call_xml) {
  const std::string pclose = std::string("</") + "parameter>";
  const std::string text =
      "<tool_call>\n<function=lookup><parameter=city>北京" + pclose + "\n</tool_call>";
  ParsedOutput o = parse_model_output(text, lookup_tools());
  CHECK_EQ(o.tool_calls.size(), size_t(1));
  CHECK_EQ(o.tool_calls[0].name, std::string("lookup"));
  Json args = Json::parse(o.tool_calls[0].arguments);
  CHECK_EQ(args["city"].as_string(), std::string("北京"));
}

TEST(protocol_parse_multiple_tool_calls) {
  const std::string text =
      "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"city\":\"北京\"}}\n</tool_call>"
      "<tool_call>\n{\"name\":\"multiply\",\"arguments\":{\"a\":12,\"b\":3}}\n</tool_call>";
  std::vector<Json> tools = lookup_tools();
  Json m = Json::object();
  Json mf = Json::object();
  mf["name"] = "multiply";
  m["type"] = "function";
  m["function"] = mf;
  tools.push_back(m);

  ParsedOutput o = parse_model_output(text, tools);
  CHECK_EQ(o.tool_calls.size(), size_t(2));
  CHECK_EQ(o.tool_calls[0].name, std::string("lookup"));
  CHECK_EQ(o.tool_calls[1].name, std::string("multiply"));
  Json args = Json::parse(o.tool_calls[1].arguments);
  CHECK_EQ(args["a"].as_int(), 12);
}

TEST(protocol_parse_tool_call_validated) {
  const std::string text =
      "<tool_call>\n{\"name\":\"other\",\"arguments\":{\"x\":1}}\n</tool_call>";
  ParsedOutput o = parse_model_output(text, lookup_tools());
  CHECK(o.tool_calls.empty());
}

TEST(protocol_parse_think_then_tool) {
  const std::string text =
      "<think>reason</think><tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"city\":\"北京\"}}\n</tool_call>";
  ParsedOutput o = parse_model_output(text, lookup_tools());
  CHECK_EQ(o.reasoning_content, std::string("reason"));
  CHECK_EQ(o.tool_calls.size(), size_t(1));
  CHECK(o.content.empty());
}

TEST(protocol_chat_completion_builder) {
  ParsedOutput out;
  out.content = "Paris.";
  Json r = make_chat_completion("id1", "m", out, "stop", 11, 7);

  CHECK_EQ(r["id"].as_string(), std::string("id1"));
  CHECK_EQ(r["object"].as_string(), std::string("chat.completion"));
  CHECK_EQ(r["model"].as_string(), std::string("m"));
  const Json& msg = r["choices"][0]["message"];
  CHECK_EQ(msg["role"].as_string(), std::string("assistant"));
  CHECK_EQ(msg["content"].as_string(), std::string("Paris."));
  CHECK_EQ(r["choices"][0]["finish_reason"].as_string(), std::string("stop"));
  CHECK_EQ(r["usage"]["prompt_tokens"].as_int(), 11);
  CHECK_EQ(r["usage"]["completion_tokens"].as_int(), 7);
  CHECK_EQ(r["usage"]["total_tokens"].as_int(), 18);
}

TEST(protocol_chat_completion_reasoning_and_tools) {
  ParsedOutput out;
  out.content = "";
  out.reasoning_content = "thinking";
  ToolCall call;
  call.id = "call_x";
  call.name = "lookup";
  call.arguments = "{\"city\":\"北京\"}";
  out.tool_calls.push_back(call);

  Json r = make_chat_completion("id2", "m", out, "tool_calls", 5, 3);
  const Json& msg = r["choices"][0]["message"];
  CHECK(msg["content"].is_null());
  CHECK_EQ(msg["reasoning_content"].as_string(), std::string("thinking"));
  CHECK_EQ(msg["tool_calls"].size(), size_t(1));
  const Json& tc = msg["tool_calls"][0];
  CHECK_EQ(tc["id"].as_string(), std::string("call_x"));
  CHECK_EQ(tc["type"].as_string(), std::string("function"));
  CHECK_EQ(tc["function"]["name"].as_string(), std::string("lookup"));
  CHECK_EQ(tc["function"]["arguments"].as_string(), std::string("{\"city\":\"北京\"}"));
  CHECK_EQ(r["choices"][0]["finish_reason"].as_string(), std::string("tool_calls"));
}

TEST(protocol_chunk_builder) {
  Json delta = Json::object();
  delta["content"] = "hi";
  Json c = make_chat_completion_chunk("id1", "m", delta, nullptr);
  CHECK_EQ(c["object"].as_string(), std::string("chat.completion.chunk"));
  CHECK_EQ(c["choices"][0]["delta"]["content"].as_string(), std::string("hi"));
  CHECK(c["choices"][0]["finish_reason"].is_null());

  std::string fr = "stop";
  Json c2 = make_chat_completion_chunk("id1", "m", delta, &fr);
  CHECK_EQ(c2["choices"][0]["finish_reason"].as_string(), std::string("stop"));
}

TEST(protocol_error_builder) {
  Json e = make_error_response("bad request", "invalid_request_error");
  CHECK_EQ(e["error"]["message"].as_string(), std::string("bad request"));
  CHECK_EQ(e["error"]["type"].as_string(), std::string("invalid_request_error"));
}

TEST(protocol_random_id) {
  std::string id = random_id("chatcmpl-", 12);
  CHECK(id.rfind("chatcmpl-", 0) == 0);
  CHECK_EQ(id.size(), std::string("chatcmpl-").size() + 24);
}
