#include "test_util.hpp"

#include "coffin/protocol.hpp"
#include "coffin/image_io.hpp"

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

TEST(protocol_preserve_thinking_min_p_effort_defaults_and_conflicts) {
  ChatCompletionRequest d = ChatCompletionRequest::from_json(Json::parse(R"({})"));
  CHECK(d.preserve_thinking);
  CHECK_NEAR(d.min_p, 0.0, 1e-9);
  // Official Qwen4 default: thinking on, effort=high when nothing is supplied.
  CHECK(d.enable_thinking);
  CHECK_EQ(d.reasoning_effort, std::string("high"));

  ChatCompletionRequest kw = ChatCompletionRequest::from_json(Json::parse(
      R"({"chat_template_kwargs":{"preserve_thinking":false,"reasoning_effort":"low"}})"));
  CHECK(!kw.preserve_thinking);
  CHECK(kw.enable_thinking);
  CHECK_EQ(kw.reasoning_effort, std::string("low"));

  // No effort supplied: thinking defaults to high, non-thinking to off.
  CHECK_EQ(ChatCompletionRequest::from_json(Json::parse(R"({"enable_thinking":true})")).reasoning_effort,
           std::string("high"));

  // Official explicit conflicts must be rejected rather than silently resolved.
  CHECK_THROWS(ChatCompletionRequest::from_json(
      Json::parse(R"({"enable_thinking":true,"reasoning_effort":"off"})")));
  CHECK_THROWS(ChatCompletionRequest::from_json(
      Json::parse(R"({"enable_thinking":false,"reasoning_effort":"high"})")));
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

TEST(protocol_parse_tool_call_xml_typed_args) {
  const std::string pclose = std::string("</") + "parameter>";
  const std::string fclose = std::string("</") + "function>";
  Json tool = Json::object();
  Json fn = Json::object();
  fn["name"] = "write_file";
  Json props = Json::object();
  Json ps = Json::object();
  ps["type"] = "string";
  props["content"] = ps;
  Json pi = Json::object();
  pi["type"] = "integer";
  props["timeout"] = pi;
  Json pn = Json::object();
  pn["type"] = "number";
  props["ratio"] = pn;
  Json pb = Json::object();
  pb["type"] = "boolean";
  props["overwrite"] = pb;
  Json pa = Json::object();
  pa["type"] = "array";
  props["tags"] = pa;
  Json po = Json::object();
  po["type"] = "object";
  props["meta"] = po;
  Json pu = Json::object();
  Json u1 = Json::object();
  u1["type"] = "integer";
  Json u2 = Json::object();
  u2["type"] = "string";
  pu["anyOf"] = Json::array();
  pu["anyOf"].push_back(u1);
  pu["anyOf"].push_back(u2);
  props["opt"] = pu;
  Json params = Json::object();
  params["type"] = "object";
  params["properties"] = props;
  fn["parameters"] = params;
  tool["type"] = "function";
  tool["function"] = fn;
  std::vector<Json> tools;
  tools.push_back(tool);

  const std::string text =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=content>\nprint(1)\n  indented\n" + pclose + "\n"
      "<parameter=timeout>\n30\n" + pclose + "\n"
      "<parameter=ratio>\n0.5\n" + pclose + "\n"
      "<parameter=overwrite>\ntrue\n" + pclose + "\n"
      "<parameter=tags>\n[\"a\", \"b\"]\n" + pclose + "\n"
      "<parameter=meta>\n{\"k\": 1}\n" + pclose + "\n"
      "<parameter=opt>\n42\n" + pclose + "\n" + fclose + "\n</tool_call>";
  ParsedOutput o = parse_model_output(text, tools);
  CHECK_EQ(o.tool_calls.size(), size_t(1));
  CHECK_EQ(o.tool_calls[0].name, std::string("write_file"));
  Json args = Json::parse(o.tool_calls[0].arguments);
  CHECK_EQ(args["content"].as_string(), std::string("print(1)\n  indented"));
  CHECK_EQ(args["timeout"].as_int(), 30);
  CHECK(args["ratio"].is_number());
  CHECK_EQ(args["ratio"].as_number(), 0.5);
  CHECK(args["overwrite"].is_bool());
  CHECK(args["overwrite"].as_bool());
  CHECK(args["tags"].is_array());
  CHECK_EQ(args["tags"].size(), size_t(2));
  CHECK(args["meta"].is_object());
  CHECK_EQ(args["meta"]["k"].as_int(), 1);
  CHECK_EQ(args["opt"].as_int(), 42);
}

TEST(protocol_parse_tool_call_xml_literal_close_in_value) {
  const std::string pclose = std::string("</") + "parameter>";
  const std::string fclose = std::string("</") + "function>";
  const std::string text =
      "<tool_call>\n<function=lookup>\n<parameter=note>\nbefore " + pclose +
      " after\n" + pclose + "\n" + fclose + "\n</tool_call>";
  ParsedOutput o = parse_model_output(text, {});
  CHECK_EQ(o.tool_calls.size(), size_t(1));
  Json args = Json::parse(o.tool_calls[0].arguments);
  CHECK_EQ(args["note"].as_string(), std::string("before " + pclose + " after"));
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

namespace {
}  // namespace

TEST(protocol_parse_text_only_untouched) {
  Json body = Json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(r.error.empty());
  CHECK(r.images.empty());
  CHECK_EQ(r.messages.size(), size_t(1));
  CHECK_EQ(r.messages[0].content, std::string("hi"));
}

TEST(protocol_parse_image_extracted_in_order) {
  Json body = Json::parse(
      R"({"messages":[{"role":"user","content":[
        {"type":"text","text":"first"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
        {"type":"text","text":"second"}]}]})");
  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(r.error.empty());
  CHECK_EQ(r.images.size(), size_t(1));
  CHECK_EQ(r.images[0].mime, std::string("image/png"));
  CHECK(r.messages[0].content.find("first") != std::string::npos);
  CHECK(r.messages[0].content.find("second") != std::string::npos);
}

TEST(protocol_parse_http_url_rejected) {
  Json body = Json::parse(
      R"({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]})");
  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(!r.error.empty());
  CHECK(r.error.find("data:") != std::string::npos);
  CHECK(r.images.empty());
}

TEST(protocol_parse_video_rejected) {
  Json body = Json::parse(
      R"({"messages":[{"role":"user","content":[
        {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}]})");
  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(!r.error.empty());
  CHECK(r.error.find("video") != std::string::npos);
}

TEST(protocol_parse_system_and_assistant_image_rejected) {
  ServerLimits limits;
  ParsedRequest sys = parse_request(Json::parse(R"({"messages":[
    {"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})"), limits);
  CHECK(!sys.error.empty());
  CHECK(sys.error.find("system") != std::string::npos);

  ParsedRequest asst = parse_request(Json::parse(R"({"messages":[
    {"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})"), limits);
  CHECK(!asst.error.empty());
  CHECK(asst.error.find("assistant") != std::string::npos);
}

TEST(protocol_parse_tool_role_image_accepted) {
  Json body = Json::parse(R"({"messages":[
    {"role":"tool","tool_call_id":"c1","content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})");
  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(r.error.empty());
  CHECK_EQ(r.images.size(), size_t(1));
}

TEST(protocol_parse_too_many_images) {
  Json content = Json::array();
  for (int i = 0; i < 5; ++i) {
    Json part = Json::object();
    part["type"] = "image_url";
    Json iu = Json::object();
    iu["url"] = "data:image/png;base64,AAAA";
    part["image_url"] = iu;
    content.push_back(part);
  }
  Json msg = Json::object();
  msg["role"] = "user";
  msg["content"] = content;
  Json body = Json::object();
  body["messages"] = Json::array();
  body["messages"].push_back(msg);

  ServerLimits limits;
  ParsedRequest r = parse_request(body, limits);
  CHECK(!r.error.empty());
  CHECK(r.error.find("too many images") != std::string::npos);
}

TEST(protocol_plan_tool_choice_none_required_named) {
  Json tools = Json::parse(R"([{"type":"function","function":{"name":"lookup","parameters":{}}}])");

  Json none = Json::object();
  none["tools"] = tools;
  none["tool_choice"] = "none";
  ToolPlan p1 = plan_tools(none);
  CHECK(p1.tools.empty());
  CHECK(p1.opener.empty());

  Json req = Json::object();
  req["tools"] = tools;
  req["tool_choice"] = "required";
  ToolPlan p2 = plan_tools(req);
  CHECK_EQ(p2.tools.size(), size_t(1));
  CHECK_EQ(p2.opener, std::string("<tool_call>\n"));

  Json named = Json::object();
  named["tools"] = tools;
  Json choice = Json::object();
  choice["type"] = "function";
  Json fn = Json::object();
  fn["name"] = "lookup";
  choice["function"] = fn;
  named["tool_choice"] = choice;
  ToolPlan p3 = plan_tools(named);
  CHECK_EQ(p3.tools.size(), size_t(1));
  CHECK_EQ(p3.opener, std::string("<tool_call>\n<function=lookup>\n"));
}

TEST(protocol_plan_legacy_functions_mapping) {
  Json body = Json::parse(R"({
    "functions": [{"name":"lookup","parameters":{"type":"object"}}],
    "function_call": "required"
  })");
  ToolPlan p = plan_tools(body);
  CHECK_EQ(p.tools.size(), size_t(1));
  CHECK_EQ(p.opener, std::string("<tool_call>\n"));
}

TEST(protocol_request_field_parity) {
  Json body = Json::parse(R"({
    "parallel_tool_calls": false,
    "stream_options": {"include_usage": true},
    "stop": ["\n", "STOP"],
    "max_tokens": 32
  })");
  ChatCompletionRequest r = ChatCompletionRequest::from_json(body);
  CHECK(!r.parallel_tool_calls);
  CHECK(r.include_usage);
  CHECK_EQ(r.stop.size(), size_t(2));
  CHECK_EQ(r.max_tokens, 32);
}

TEST(protocol_answer_filter_think_routing_and_holdback) {
  AnswerFilter f(true);  // prompt 已打开推理段，首段即推理
  StreamEvent e1 = f.push("We need ");
  StreamEvent e2 = f.push("</think>");
  StreamEvent e3 = f.push("Paris.");
  StreamEvent e4 = f.finish();
  CHECK_EQ(e1.reasoning, std::string("We need "));
  CHECK_EQ(e2.reasoning, std::string(""));
  CHECK_EQ(e3.content, std::string("Paris."));
  CHECK(e4.content.empty());

  // 被拆开的工具标记不能漏进答案。
  AnswerFilter g;
  StreamEvent a = g.push("Let me check.");
  StreamEvent b = g.push("<tool_ca");
  StreamEvent c = g.push("ll>");
  StreamEvent d = g.finish();
  CHECK(a.content.find("<tool_call>") == std::string::npos);
  CHECK((b.content + c.content + d.content).find("<tool_call>") == std::string::npos);
}

TEST(protocol_stop_string_and_array) {
  ChatCompletionRequest s =
      ChatCompletionRequest::from_json(Json::parse(R"({"stop":"END"})"));
  CHECK_EQ(s.stop.size(), size_t(1));
  CHECK_EQ(s.stop[0], std::string("END"));

  ChatCompletionRequest a = ChatCompletionRequest::from_json(
      Json::parse(R"({"stop":["A","B"],"max_tokens":8})"));
  CHECK_EQ(a.stop.size(), size_t(2));
  CHECK_EQ(a.stop[1], std::string("B"));
  CHECK_EQ(a.max_tokens, 8);

  ChatCompletionRequest e =
      ChatCompletionRequest::from_json(Json::parse(R"({"stop":[]})"));
  CHECK(e.stop.empty());
}

