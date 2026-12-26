// Coffin.cpp -- OpenAI chat-completions request parsing, model-output parsing, response builders.
#include "coffin/protocol.hpp"
#include "coffin/image_io.hpp"

#include <cctype>
#include <ctime>
#include <random>
#include <set>
#include <stdexcept>

namespace coffin {

namespace {

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string random_hex(int nbytes) {
  static std::random_device rd;
  std::string out;
  const char hx[] = "0123456789abcdef";
  for (int i = 0; i < nbytes; ++i) {
    int b = std::uniform_int_distribution<int>(0, 255)(rd);
    out.push_back(hx[(b >> 4) & 15]);
    out.push_back(hx[b & 15]);
  }
  return out;
}

std::string extract_balanced(const std::string& s, size_t start) {
  if (start >= s.size()) return "";
  char open = s[start];
  char close = open == '{' ? '}' : ']';
  int depth = 0;
  bool inStr = false, esc = false;
  for (size_t i = start; i < s.size(); ++i) {
    char c = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') inStr = false;
    } else {
      if (c == '"') inStr = true;
      else if (c == open) ++depth;
      else if (c == close) {
        --depth;
        if (depth == 0) return s.substr(start, i - start + 1);
      }
    }
  }
  return "";
}

std::set<std::string> tool_names(const std::vector<Json>& tools) {
  std::set<std::string> names;
  for (const Json& t : tools) {
    const Json* fn = t.find("function");
    const Json f = (fn && fn->is_object()) ? *fn : t;
    if (f.is_object()) {
      std::string n = f.get_string("name", "");
      if (!n.empty()) names.insert(n);
    }
  }
  return names;
}

void split_thinking(const std::string& text, std::string& thinking, std::string& answer) {
  const std::string o = "<think>", c = "</think>";
  size_t io = text.find(o);
  size_t ic = text.find(c);
  if (io != std::string::npos && ic != std::string::npos && ic > io) {
    thinking = trim(text.substr(io + o.size(), ic - (io + o.size())));
    answer = trim(text.substr(0, io) + text.substr(ic + c.size()));
  } else if (ic != std::string::npos) {
    thinking = trim(text.substr(0, ic));
    answer = trim(text.substr(ic + c.size()));
  } else if (io != std::string::npos) {
    thinking = trim(text.substr(io + o.size()));
    answer = trim(text.substr(0, io));
  } else {
    thinking = "";
    answer = trim(text);
  }
}

bool thinking_flag(const Json& v) {
  if (v.is_bool()) return v.as_bool();
  if (v.is_string()) {
    std::string s = trim(v.as_string());
    return !(s.empty() || s == "false" || s == "none" || s == "off" || s == "disabled");
  }
  if (v.is_object()) {
    const Json* inner = v.find("type");
    if (!inner) inner = v.find("enabled");
    if (inner && inner->is_bool()) return inner->as_bool();
    if (inner && inner->is_string()) {
      std::string s = trim(inner->as_string());
      return s == "enabled" || s == "true" || s == "on" || s == "auto";
    }
  }
  return false;
}

bool parse_thinking(const Json& body) {
  if (body.contains("enable_thinking")) return thinking_flag(body["enable_thinking"]);
  if (body.contains("thinking")) return thinking_flag(body["thinking"]);
  if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
    const Json& kw = body["chat_template_kwargs"];
    if (kw.contains("enable_thinking")) return kw["enable_thinking"].as_bool(false);
  }
  if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
    std::string e = trim(body["reasoning_effort"].as_string());
    return !(e.empty() || e == "none" || e == "off" || e == "disabled");
  }
  return false;
}

ChatMessage parse_message(const Json& mj) {
  ChatMessage m;
  m.role = mj.get_string("role", "user");

  const Json* c = mj.find("content");
  if (c && c->is_string()) {
    m.content = c->as_string();
  } else if (c && c->is_array()) {
    std::string s;
    for (const Json& p : c->items()) {
      if (p.is_string()) {
        s += p.as_string();
      } else if (p.is_object()) {
        if (p.get_string("type", "text") == "text") s += p.get_string("text", "");
      }
    }
    m.content = s;
  }

  m.reasoning_content = mj.get_string("reasoning_content", "");
  if (m.reasoning_content.empty()) m.reasoning_content = mj.get_string("reasoning", "");
  m.name = mj.get_string("name", "");
  m.tool_call_id = mj.get_string("tool_call_id", "");

  if (mj.contains("tool_calls") && mj["tool_calls"].is_array()) {
    for (const Json& tc : mj["tool_calls"].items()) {
      ToolCall call;
      call.id = tc.get_string("id", "");
      call.type = tc.get_string("type", "function");
      const Json* fn = tc.find("function");
      if (fn && fn->is_object()) {
        call.name = fn->get_string("name", "");
        Json args = fn->contains("arguments") ? (*fn)["arguments"] : Json();
        call.arguments = args.is_string() ? args.as_string() : args.dump();
      } else {
        call.name = tc.get_string("name", "");
        Json args = tc.contains("arguments") ? tc["arguments"] : Json();
        call.arguments = args.is_string() ? args.as_string() : args.dump();
      }
      m.tool_calls.push_back(call);
    }
  }
  return m;
}

std::string normalize_role(const std::string& role) {
  if (role == "developer") return "system";
  if (role == "function") return "tool";
  if (role == "system" || role == "user" || role == "assistant" || role == "tool") return role;
  return "user";
}

// 从图像片段取出 URL：兼容 ``image_url`` 为对象或字符串、``image`` 字段两种形状。
std::string part_image_url(const Json& part) {
  const Json* iu = part.find("image_url");
  if (iu) {
    if (iu->is_string()) return iu->as_string();
    if (iu->is_object()) return iu->get_string("url", "");
  }
  return part.get_string("image", "");
}

// Build a closing tag from parts so the source never carries a literal
// parameter-close tag in one token.
std::string param_close_tag() { return std::string("</") + "parameter>"; }

ToolCall parse_block(const std::string& block) {
  ToolCall call;
  call.id = "call_" + random_hex(12);

  size_t br = block.find('{');
  if (br != std::string::npos) {
    std::string sub = extract_balanced(block, br);
    if (!sub.empty()) {
      try {
        Json obj = Json::parse(sub);
        if (obj.is_object()) {
          std::string name = obj.get_string("name", "");
          const Json* fn = obj.find("function");
          if (name.empty() && fn && fn->is_object()) name = fn->get_string("name", "");
          Json args;
          if (obj.contains("arguments")) args = obj["arguments"];
          else if (fn && fn->is_object() && fn->contains("arguments")) args = (*fn)["arguments"];
          call.name = name;
          call.arguments = args.is_string() ? args.as_string() : args.dump();
          return call;
        }
      } catch (...) {
      }
    }
  }

  size_t fo = block.find("<function=");
  if (fo != std::string::npos) {
    size_t gt = block.find('>', fo + 10);
    if (gt != std::string::npos) {
      call.name = trim(block.substr(fo + 10, gt - fo - 10));
      Json args = Json::object();
      const std::string pclose = param_close_tag();
      size_t pos = gt + 1;
      while (true) {
        size_t po = block.find("<parameter=", pos);
        if (po == std::string::npos) break;
        size_t pgt = block.find('>', po + 11);
        if (pgt == std::string::npos) break;
        std::string key = trim(block.substr(po + 11, pgt - po - 11));
        size_t pc = block.find(pclose, pgt + 1);
        std::string val;
        if (pc == std::string::npos) {
          val = block.substr(pgt + 1);
          pos = block.size();
        } else {
          val = block.substr(pgt + 1, pc - pgt - 1);
          pos = pc + pclose.size();
        }
        args[key] = trim(val);
      }
      call.arguments = args.dump();
      return call;
    }
  }

  return call;
}

}  // namespace

namespace {

// 占位符：模板里图像位置的标记串，后续分词器映射成特殊 token，再由预处理展开。
const char* kVisionStart = "<|vision_start|>";
const char* kImagePad = "<|image_pad|>";
const char* kVisionEnd = "<|vision_end|>";

Json wrap_legacy_function(const Json& fn) {
  Json tool = Json::object();
  tool["type"] = "function";
  tool["function"] = fn;
  return tool;
}

}  // namespace

ToolPlan plan_tools(const Json& body) {
  ToolPlan plan;
  std::vector<Json> tools;
  if (body.contains("tools") && body["tools"].is_array()) {
    tools = body["tools"].items();
  } else if (body.contains("functions") && body["functions"].is_array()) {
    for (const Json& fn : body["functions"].items()) tools.push_back(wrap_legacy_function(fn));
  }

  Json choice;
  if (body.contains("tool_choice")) choice = body["tool_choice"];
  else if (body.contains("function_call")) choice = body["function_call"];

  std::string choice_str;
  std::string named;
  if (choice.is_string()) {
    choice_str = choice.as_string();
  } else if (choice.is_object()) {
    choice_str = choice.get_string("type", "");
    const Json* fn = choice.find("function");
    if (fn && fn->is_object()) named = fn->get_string("name", "");
  }

  if (choice_str == "none") {
    tools.clear();
  } else if (choice_str == "required" || choice_str == "any") {
    plan.opener = "<tool_call>\n";
  } else if (choice_str == "function" && !named.empty()) {
    std::vector<Json> kept;
    for (const Json& t : tools) {
      const Json* f = t.find("function");
      const Json fv = (f && f->is_object()) ? *f : t;
      if (fv.get_string("name", "") == named) kept.push_back(t);
    }
    tools = kept;
    plan.opener = "<tool_call>\n<function=" + named + ">\n";
  }
  plan.tools = std::move(tools);
  return plan;
}

ParsedRequest parse_request(const Json& body, const ServerLimits& limits) {
  ParsedRequest res;
  if (!body.contains("messages") || !body["messages"].is_array()) {
    res.error = "messages must be an array";
    return res;
  }

  int total_b64 = 0;
  for (const Json& mj : body["messages"].items()) {
    ChatMessage m = parse_message(mj);
    m.role = normalize_role(m.role);

    std::string content;
    std::vector<ImagePart> msg_images;

    const Json* c = mj.find("content");
    if (c && c->is_array()) {
      for (const Json& part : c->items()) {
        if (!part.is_object()) {
          if (part.is_string()) content += part.as_string();
          continue;
        }
        std::string type = part.get_string("type", "text");
        if (type == "text") {
          content += part.get_string("text", "");
        } else if (type == "image_url" || type == "image") {
          std::string url = part_image_url(part);
          DataUrlMeta meta;
          try {
            meta = parse_data_url(url, limits.max_image_bytes);
          } catch (const std::exception& e) {
            res.error = e.what();
            return res;
          }
          ImagePart img;
          img.b64 = meta.b64;
          img.mime = meta.mime;
          msg_images.push_back(img);
          total_b64 += static_cast<int>(meta.b64.size());
          content += kVisionStart + std::string(kImagePad) + kVisionEnd;
        } else if (type == "video" || type == "video_url" || type == "input_video") {
          res.error = "video parts are not supported by this engine";
          return res;
        } else if (type == "input_audio") {
          res.error = "audio parts are not supported by this engine";
          return res;
        } else {
          res.error = "unsupported content part type: " + type;
          return res;
        }
      }
    } else if (c) {
      content = m.content;
    }

    if (!msg_images.empty() && (m.role == "system" || m.role == "assistant")) {
      res.error = m.role == "system"
                      ? "images are not accepted in system messages; move them into a user turn "
                        "(the chat template has no image slot there)"
                      : "images are not accepted in assistant messages";
      return res;
    }

    m.content = content;
    res.messages.push_back(m);
    res.images.insert(res.images.end(), msg_images.begin(), msg_images.end());
  }

  if (static_cast<int>(res.images.size()) > limits.max_images) {
    res.error = "too many images in one request (limit " + std::to_string(limits.max_images) + ")";
    return res;
  }
  if (total_b64 > limits.max_image_total_bytes) {
    res.error = "image payload exceeds the per-request base64 limit";
    return res;
  }
  return res;
}

// AnswerFilter：把增量文本分到推理段/答案段，并扣住跨片段拆开的标记。
AnswerFilter::AnswerFilter(bool prompt_opens_think) : in_think_(prompt_opens_think) {}

StreamEvent AnswerFilter::push(const std::string& text) {
  StreamEvent ev;
  pending_ += text;

  static const std::string kThinkOpen = "<think>", kThinkClose = "</think>";
  static const std::string kToolOpen = "<tool_call>", kToolClose = "</tool_call>";
  static const std::string kFuncOpen = "<function=";

  struct Tag { const std::string* str; int kind; };
  static const Tag kTags[] = {
      {&kThinkOpen, 1}, {&kThinkClose, 2}, {&kToolOpen, 3},
      {&kToolClose, 4}, {&kFuncOpen, 5},
  };

  bool in_tool = false;
  while (true) {
    size_t earliest = std::string::npos;
    const Tag* hit = nullptr;
    for (const Tag& t : kTags) {
      size_t p = pending_.find(*t.str);
      if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
        earliest = p;
        hit = &t;
      }
    }
    if (hit == nullptr) break;

    // 标记前的文本按当前状态分流。
    std::string before = pending_.substr(0, earliest);
    if (!in_tool) {
      if (in_think_) ev.reasoning += before;
      else ev.content += before;
    }
    pending_ = pending_.substr(earliest + hit->str->size());

    switch (hit->kind) {
      case 1: in_think_ = true; break;
      case 2: in_think_ = false; break;
      case 3: in_tool = true; break;
      case 4: in_tool = false; break;
      default: break;
    }
  }

  // 扣住尾部不完整的标签片段（最长标记 14 字符），避免把拆开的 ``<tool_call>`` 漏进答案。
  if (!pending_.empty()) {
    size_t lt = pending_.rfind('<');
    if (lt != std::string::npos && pending_.size() - lt <= 14) {
      std::string hold = pending_.substr(lt);
      std::string keep = pending_.substr(0, lt);
      if (!in_tool) {
        if (in_think_) ev.reasoning += keep;
        else ev.content += keep;
      }
      pending_ = hold;
    } else {
      if (!in_tool) {
        if (in_think_) ev.reasoning += pending_;
        else ev.content += pending_;
      }
      pending_.clear();
    }
  }
  return ev;
}

StreamEvent AnswerFilter::finish() {
  StreamEvent ev;
  if (!pending_.empty()) {
    if (in_think_) ev.reasoning = pending_;
    else ev.content = pending_;
    pending_.clear();
  }
  return ev;
}

ChatCompletionRequest ChatCompletionRequest::from_json(const Json& body) {
  ChatCompletionRequest r;
  r.model = body.get_string("model", "");
  r.stream = body.get_bool("stream", false);
  r.temperature = body.get_number("temperature", 0.0);
  r.top_p = body.get_number("top_p", 1.0);
  r.top_k = body.get_int("top_k", 0);
  r.presence_penalty = body.get_number("presence_penalty", 0.0);
  r.ignore_eos = body.get_bool("ignore_eos", false);

  if (body.contains("max_completion_tokens")) r.max_tokens = body.get_int("max_completion_tokens", r.max_tokens);
  else if (body.contains("max_tokens")) r.max_tokens = body.get_int("max_tokens", r.max_tokens);
  else if (body.contains("max_new_tokens")) r.max_tokens = body.get_int("max_new_tokens", r.max_tokens);

  r.enable_thinking = parse_thinking(body);

  ToolPlan plan = plan_tools(body);
  r.tools = plan.tools;
  r.opener = plan.opener;

  if (body.contains("tool_choice")) {
    const Json& tc = body["tool_choice"];
    if (tc.is_string()) r.tool_choice = tc.as_string();
    else if (tc.is_object() || tc.is_array()) r.tool_choice = tc.dump();
  }

  if (body.contains("stop") && body["stop"].is_array()) {
    for (const Json& s : body["stop"].items()) {
      if (s.is_string()) r.stop.push_back(s.as_string());
    }
  }
  r.parallel_tool_calls = body.get_bool("parallel_tool_calls", true);

  if (body.contains("stream_options") && body["stream_options"].is_object()) {
    r.include_usage = body["stream_options"].get_bool("include_usage", false);
  }

  if (body.contains("messages") && body["messages"].is_array()) {
    for (const Json& mj : body["messages"].items()) r.messages.push_back(parse_message(mj));
  }
  return r;
}

ParsedOutput parse_model_output(const std::string& text, const std::vector<Json>& tools) {
  ParsedOutput out;
  std::string thinking, answer;
  split_thinking(text, thinking, answer);
  out.reasoning_content = thinking;

  std::set<std::string> names = tool_names(tools);

  const std::string open_tag = "<tool_call>", close_tag = "</tool_call>";
  std::vector<std::string> blocks;
  std::vector<std::pair<size_t, size_t>> spans;
  size_t pos = 0;
  while (true) {
    size_t i = answer.find(open_tag, pos);
    if (i == std::string::npos) break;
    size_t body = i + open_tag.size();
    size_t j = answer.find(close_tag, body);
    if (j == std::string::npos) {
      blocks.push_back(answer.substr(body));
      spans.push_back({i, answer.size()});
      break;
    }
    blocks.push_back(answer.substr(body, j - body));
    spans.push_back({i, j + close_tag.size()});
    pos = j + close_tag.size();
  }

  for (const std::string& block : blocks) {
    ToolCall call = parse_block(block);
    if (call.name.empty()) continue;
    if (!names.empty() && !names.count(call.name)) continue;
    out.tool_calls.push_back(call);
  }

  std::string content;
  size_t last = 0;
  for (const auto& sp : spans) {
    content += answer.substr(last, sp.first - last);
    last = sp.second;
  }
  content += answer.substr(last);
  out.content = trim(content);
  return out;
}

Json make_usage(int prompt_tokens, int completion_tokens, int total_tokens,
                int reasoning_tokens) {
  Json u = Json::object();
  u["prompt_tokens"] = prompt_tokens;
  u["completion_tokens"] = completion_tokens;
  u["total_tokens"] = total_tokens;
  u["reasoning_tokens"] = reasoning_tokens;
  return u;
}

Json make_chat_completion(const std::string& id, const std::string& model,
                          const ParsedOutput& out, const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens, int reasoning_tokens) {
  Json msg = Json::object();
  msg["role"] = "assistant";
  msg["content"] = out.content.empty() ? Json(nullptr) : Json(out.content);
  if (!out.reasoning_content.empty()) msg["reasoning_content"] = out.reasoning_content;
  if (!out.tool_calls.empty()) {
    Json arr = Json::array();
    for (const ToolCall& c : out.tool_calls) {
      Json fn = Json::object();
      fn["name"] = c.name;
      fn["arguments"] = c.arguments;
      Json tc = Json::object();
      tc["id"] = c.id;
      tc["type"] = "function";
      tc["function"] = fn;
      arr.push_back(tc);
    }
    msg["tool_calls"] = arr;
  }

  Json choice = Json::object();
  choice["index"] = 0;
  choice["message"] = msg;
  choice["finish_reason"] = finish_reason;
  Json choices = Json::array();
  choices.push_back(choice);

  Json r = Json::object();
  r["id"] = id;
  r["object"] = "chat.completion";
  r["created"] = static_cast<int64_t>(std::time(nullptr));
  r["model"] = model;
  r["choices"] = choices;
  r["usage"] = make_usage(prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                          reasoning_tokens);
  return r;
}

Json make_chat_completion_chunk(const std::string& id, const std::string& model,
                                const Json& delta, const std::string* finish_reason) {
  Json choice = Json::object();
  choice["index"] = 0;
  choice["delta"] = delta;
  choice["finish_reason"] = finish_reason ? Json(*finish_reason) : Json(nullptr);
  Json choices = Json::array();
  choices.push_back(choice);

  Json r = Json::object();
  r["id"] = id;
  r["object"] = "chat.completion.chunk";
  r["created"] = static_cast<int64_t>(std::time(nullptr));
  r["model"] = model;
  r["choices"] = choices;
  return r;
}

Json make_error_response(const std::string& message, const std::string& type) {
  Json e = Json::object();
  e["message"] = message;
  e["type"] = type;
  Json r = Json::object();
  r["error"] = e;
  return r;
}

std::string random_id(const std::string& prefix, int nbytes) {
  return prefix + random_hex(nbytes);
}

}  // namespace coffin
