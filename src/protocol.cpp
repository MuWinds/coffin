// Coffin.cpp -- OpenAI chat-completions request parsing, model-output parsing, response builders.
#include "coffin/protocol.hpp"
#include "coffin/image_io.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <initializer_list>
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

// Lowercase + trim a reasoning effort value. Aliases (none/disabled) map to
// "off"; unknown values are kept verbatim so the template layer can reject them.
std::string normalize_effort(const std::string& raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  s = trim(s);
  if (s.empty() || s == "none" || s == "disabled") return "off";
  return s;
}

// Whether an effort value means "active thinking" (anything but off).
bool effort_active(const std::string& effort) { return effort != "off"; }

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
          if (!name.empty()) {
            call.name = name;
            call.arguments = args.is_string() ? args.as_string() : args.dump();
            return call;
          }
          // A JSON object without a function name (e.g. an object-valued XML
          // parameter) is not a Hermes-style call; fall through to XML parsing.
        }
      } catch (...) {
      }
    }
  }

  // Qwen3-Coder / Qwen4 XML format, mirroring vLLM's qwen3_xml / qwen4 tool
  // parser and SGLang's qwen3_coder detector: a function tag named after the
  // tool, then repeated parameter tags with the raw value between the open and
  // close tags.
  size_t fo = block.find("<function=");
  if (fo != std::string::npos) {
    size_t gt = block.find('>', fo + 10);
    if (gt != std::string::npos) {
      call.name = trim(block.substr(fo + 10, gt - fo - 10));
      Json args = Json::object();
      const std::string pclose = param_close_tag();
      const std::string popen = "<parameter=";
      const std::string fclose = std::string("</") + "function>";
      size_t pos = gt + 1;
      size_t fend = block.find(fclose, pos);
      if (fend == std::string::npos) fend = block.size();
      while (pos < fend) {
        size_t po = block.find(popen, pos);
        if (po == std::string::npos || po >= fend) break;
        size_t pgt = block.find('>', po + popen.size());
        if (pgt == std::string::npos || pgt >= fend) break;
        std::string key = trim(block.substr(po + popen.size(), pgt - (po + popen.size())));
        const size_t val_start = pgt + 1;
        size_t end_pos = std::string::npos;
        size_t next_pos = std::string::npos;
        // The close tag only counts when followed (after whitespace) by the
        // next parameter, the function close, or the end of the block, so a
        // value may itself contain the literal closing tag.
        size_t cand = block.find(pclose, val_start);
        while (cand != std::string::npos && cand < fend) {
          size_t k = cand + pclose.size();
          while (k < block.size() &&
                 (block[k] == ' ' || block[k] == '\t' || block[k] == '\n' || block[k] == '\r')) {
            ++k;
          }
          bool legit = (k >= block.size()) || block.compare(k, popen.size(), popen) == 0 ||
                       block.compare(k, fclose.size(), fclose) == 0;
          if (legit) {
            end_pos = cand;
            next_pos = k;
            break;
          }
          cand = block.find(pclose, cand + pclose.size());
        }
        if (end_pos == std::string::npos) {
          // Missing close tag: stop at the next parameter or at the function close.
          size_t np = block.find(popen, val_start);
          if (np != std::string::npos && np < fend) {
            end_pos = np;
            next_pos = np;
          } else {
            end_pos = fend;
            next_pos = fend;
          }
        }
        std::string val = block.substr(val_start, end_pos - val_start);
        // Reference parsers strip exactly one leading and one trailing newline;
        // other whitespace belongs to the value (code blocks, indentation).
        if (!val.empty() && val.front() == '\n') val.erase(val.begin());
        if (!val.empty() && val.back() == '\n') val.pop_back();
        args[key] = val;
        pos = next_pos;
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
  // Defaults follow the official Qwen4 generation_config recommendations, which differ
  // between thinking and non-thinking mode:
  //   thinking     : T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0.0
  //   non-thinking : T=0.7, top_p=0.80, top_k=20, min_p=0, presence_penalty=1.5
  // vLLM/SGLang semantics for frequency_penalty / repetition_penalty and
  // llama.cpp semantics for no_repeat_ngram_size are honored too (the latter
  // defaults to 0 = off; no implicit anti-repetition workaround).
  const Json* kw = body.find("chat_template_kwargs");
  const bool kw_obj = kw && kw->is_object();

  // Explicit thinking flag: top-level enable_thinking, then thinking, then
  // chat_template_kwargs.enable_thinking (the existing Qwen4 behaviour).
  bool flag_explicit = false;
  bool flag_value = false;
  if (body.contains("enable_thinking")) {
    flag_explicit = true;
    flag_value = thinking_flag(body["enable_thinking"]);
  } else if (body.contains("thinking")) {
    flag_explicit = true;
    flag_value = thinking_flag(body["thinking"]);
  } else if (kw_obj && kw->contains("enable_thinking")) {
    flag_explicit = true;
    flag_value = (*kw)["enable_thinking"].as_bool(false);
  }

  // Reasoning effort: top-level then chat_template_kwargs.reasoning_effort.
  std::string effort_raw;
  if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
    effort_raw = trim(body["reasoning_effort"].as_string());
  } else if (kw_obj && kw->contains("reasoning_effort") &&
             (*kw)["reasoning_effort"].is_string()) {
    effort_raw = trim((*kw)["reasoning_effort"].as_string());
  }
  const bool effort_explicit = !effort_raw.empty();
  std::string effort = normalize_effort(effort_raw);

  // Official Qwen4 chat template default: thinking on with effort=high when no
  // explicit thinking flag or reasoning_effort is supplied.
  bool think;
  if (flag_explicit) think = flag_value;
  else if (effort_explicit) think = effort_active(effort);
  else think = true;

  // Official explicit conflicts must not be silently resolved:
  //   enable_thinking=false + effort != off
  //   enable_thinking=true  + effort == off
  if (flag_explicit && effort_explicit) {
    if (flag_value && effort == "off") {
      throw std::invalid_argument("enable_thinking=true conflicts with reasoning_effort=off");
    }
    if (!flag_value && effort_active(effort)) {
      throw std::invalid_argument("enable_thinking=false conflicts with reasoning_effort=" + effort);
    }
  }
  r.enable_thinking = think;
  if (!effort_explicit) effort = think ? "high" : "off";
  r.reasoning_effort = effort;

  // preserve_thinking: top-level then chat_template_kwargs, default true.
  bool preserve = body.get_bool("preserve_thinking", true);
  if (kw_obj && kw->contains("preserve_thinking")) {
    preserve = (*kw)["preserve_thinking"].as_bool(preserve);
  }
  r.preserve_thinking = preserve;
  r.min_p = body.get_number("min_p", 0.0);

  const bool thinking = r.enable_thinking;
  r.temperature = body.get_number("temperature", thinking ? 1.0 : 0.7);
  r.top_p = body.get_number("top_p", thinking ? 0.95 : 0.8);
  r.top_k = body.get_int("top_k", 20);
  r.presence_penalty = body.get_number("presence_penalty", thinking ? 0.0 : 1.5);
  r.frequency_penalty = body.get_number("frequency_penalty", 0.0);
  r.repetition_penalty = body.get_number("repetition_penalty", 1.0);
  r.no_repeat_ngram_size = body.get_int("no_repeat_ngram_size", 0);
  r.ignore_eos = body.get_bool("ignore_eos", false);

  if (body.contains("max_completion_tokens")) r.max_tokens = body.get_int("max_completion_tokens", r.max_tokens);
  else if (body.contains("max_tokens")) r.max_tokens = body.get_int("max_tokens", r.max_tokens);
  else if (body.contains("max_new_tokens")) r.max_tokens = body.get_int("max_new_tokens", r.max_tokens);

  ToolPlan plan = plan_tools(body);
  r.tools = plan.tools;
  r.opener = plan.opener;

  if (body.contains("tool_choice")) {
    const Json& tc = body["tool_choice"];
    if (tc.is_string()) r.tool_choice = tc.as_string();
    else if (tc.is_object() || tc.is_array()) r.tool_choice = tc.dump();
  }

  if (body.contains("stop")) {
    const Json& s = body["stop"];
    if (s.is_string()) {
      if (!s.as_string().empty()) r.stop.push_back(s.as_string());
    } else if (s.is_array()) {
      for (const Json& item : s.items()) {
        if (item.is_string() && !item.as_string().empty()) r.stop.push_back(item.as_string());
      }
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

namespace {

// --- Schema-driven argument typing, mirroring vLLM's qwen3_xml/qwen4 tool
// parser and SGLang's qwen3_coder detector ----------------------------------

// The JSON-Schema property object a tool declares for one argument (nullptr
// when the tool/schema is unknown).
const Json* schema_arg_prop(const std::vector<Json>& tools, const std::string& fn_name,
                            const std::string& key) {
  for (const Json& t : tools) {
    const Json* f = t.find("function");
    const Json* fv = (f && f->is_object()) ? f : &t;
    if (fv->get_string("name", "") != fn_name) continue;
    const Json* params = fv->find("parameters");
    if (!params || !params->is_object()) return nullptr;
    const Json* props = params->find("properties");
    if (!props || !props->is_object()) return nullptr;
    const Json* prop = props->find(key);
    if (prop && prop->is_object()) return prop;
    return nullptr;
  }
  return nullptr;
}

// All declared types of a property: "type" (string or array) plus anyOf/oneOf.
std::vector<std::string> schema_types(const Json* prop) {
  std::vector<std::string> out;
  if (!prop) return out;
  auto add_type = [&](const Json& v) {
    if (v.is_string()) {
      out.push_back(v.as_string());
    } else if (v.is_array()) {
      for (const Json& e : v.items()) {
        if (e.is_string()) out.push_back(e.as_string());
      }
    }
  };
  const Json* ty = prop->find("type");
  if (ty) add_type(*ty);
  for (const char* ukey : {"anyOf", "oneOf"}) {
    const Json* u = prop->find(ukey);
    if (u && u->is_array()) {
      for (const Json& e : u->items()) {
        if (!e.is_object()) continue;
        const Json* t2 = e.find("type");
        if (t2) add_type(*t2);
      }
    }
  }
  return out;
}

bool type_in(const std::string& t, std::initializer_list<const char*> names) {
  for (const char* n : names) {
    if (t == n) return true;
  }
  return false;
}
bool is_bool_type(const std::string& t) { return type_in(t, {"boolean", "bool", "binary"}); }
bool is_int_type(const std::string& t) {
  return t.rfind("int", 0) == 0 || t.rfind("uint", 0) == 0 || t.rfind("long", 0) == 0 ||
         t.rfind("short", 0) == 0 || t.rfind("unsigned", 0) == 0;
}
bool is_num_type(const std::string& t) { return t.rfind("num", 0) == 0 || t.rfind("float", 0) == 0; }
bool is_arr_type(const std::string& t) { return type_in(t, {"arr"}) || t.rfind("list", 0) == 0 || t == "array"; }
bool is_obj_type(const std::string& t) { return t.rfind("dict", 0) == 0 || t == "object"; }

bool parse_whole_int(const std::string& s, long long& out) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  out = std::strtoll(s.c_str(), &end, 10);
  return errno == 0 && end && *end == '\0';
}

bool parse_whole_number(const std::string& s, double& out) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  if (errno != 0 || !end || *end != '\0') return false;
  // strtod accepts "nan"/"inf"/hex floats; the XML text format does not.
  for (char c : s) {
    if (std::isalpha(static_cast<unsigned char>(c)) && c != 'e' && c != 'E') return false;
  }
  return true;
}

// The XML parameter format carries values as plain text. Cast a string value
// back to the type the tool schema declares, so executors receive
// {"timeout": 30} rather than {"timeout": "30"}. Rules follow the reference
// parsers: "null" (case-insensitive) -> null; union types resolved with
// precedence boolean > integer > number > array > object > string; a single
// boolean parameter that is neither true nor false degrades to false; numeric
// / container parsing failures keep the raw string.
void coerce_tool_arguments(ToolCall& call, const std::vector<Json>& tools) {
  Json args;
  try {
    args = Json::parse(call.arguments);
  } catch (...) {
    return;
  }
  if (!args.is_object()) return;
  bool changed = false;
  for (auto& kv : args.members()) {
    if (!kv.second.is_string()) continue;
    const std::string raw = kv.second.as_string();
    const Json* prop = schema_arg_prop(tools, call.name, kv.first);
    const std::vector<std::string> types = schema_types(prop);

    std::string low = raw;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    Json out = raw;
    bool converted = false;
    if (low == "null") {
      out = Json(nullptr);
      converted = true;
    } else if (!types.empty()) {
      bool want_bool = false, want_int = false, want_num = false;
      bool want_arr = false, want_obj = false, want_str = false;
      for (const std::string& t : types) {
        if (is_bool_type(t)) want_bool = true;
        else if (is_int_type(t)) want_int = true;
        else if (is_num_type(t)) want_num = true;
        else if (is_arr_type(t)) want_arr = true;
        else if (is_obj_type(t)) want_obj = true;
        else want_str = true;  // "string" and any unrecognised keyword
      }
      const bool multi = (static_cast<int>(want_bool) + static_cast<int>(want_int) +
                          static_cast<int>(want_num) + static_cast<int>(want_arr) +
                          static_cast<int>(want_obj) + static_cast<int>(want_str)) > 1;
      bool done = false;
      if (want_bool) {
        if (multi) {
          if (low == "true" || low == "false") {
            out = Json(low == "true");
            converted = done = true;
          }
        } else {
          out = Json(low == "true");
          converted = done = true;
        }
      }
      if (!done && want_int) {
        long long iv = 0;
        if (parse_whole_int(raw, iv)) {
          out = Json(static_cast<int64_t>(iv));
          converted = done = true;
        }
      }
      if (!done && want_num) {
        double dv = 0.0;
        if (parse_whole_number(raw, dv)) {
          const bool plain_int = raw.find('.') == std::string::npos &&
                                 raw.find('e') == std::string::npos && raw.find('E') == std::string::npos;
          if (plain_int && dv == std::floor(dv) && std::fabs(dv) < 9.0e15) {
            out = Json(static_cast<int64_t>(dv));
          } else {
            out = Json(dv);
          }
          converted = done = true;
        }
      }
      if (!done && want_arr) {
        try {
          Json p = Json::parse(raw);
          if (p.is_array()) {
            out = p;
            converted = done = true;
          }
        } catch (...) {
        }
      }
      if (!done && want_obj) {
        try {
          Json p = Json::parse(raw);
          if (p.is_object()) {
            out = p;
            converted = done = true;
          }
        } catch (...) {
        }
      }
    }
    if (converted) {
      kv.second = out;
      changed = true;
    }
  }
  if (changed) call.arguments = args.dump();
}

}  // namespace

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

  // The forced opener may already have emitted `<tool_call>` in the prompt, so
  // the model starts directly at `<function=...>`; treat the whole frame as one
  // tool-call block when no `<tool_call>` wrapper is present.
  if (blocks.empty() && answer.find("<function=") != std::string::npos) {
    blocks.push_back(answer);
    spans.push_back({0, answer.size()});
  }

  for (const std::string& block : blocks) {
    ToolCall call = parse_block(block);
    if (call.name.empty()) continue;
    if (!names.empty() && !names.count(call.name)) continue;
    if (!tools.empty()) coerce_tool_arguments(call, tools);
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
                int reasoning_tokens, int cached_tokens) {
  Json u = Json::object();
  u["prompt_tokens"] = prompt_tokens;
  u["completion_tokens"] = completion_tokens;
  u["total_tokens"] = total_tokens;
  u["reasoning_tokens"] = reasoning_tokens;
  // OpenAI-compatible prompt-cache accounting: tokens served by the prefix cache.
  if (cached_tokens >= 0) {
    Json d = Json::object();
    d["cached_tokens"] = cached_tokens;
    u["prompt_tokens_details"] = d;
  }
  return u;
}

Json make_chat_completion(const std::string& id, const std::string& model,
                          const ParsedOutput& out, const std::string& finish_reason,
                          int prompt_tokens, int completion_tokens, int reasoning_tokens,
                          int cached_tokens) {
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
                          reasoning_tokens, cached_tokens);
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
