// Coffin.cpp -- built-in HTTP server (OpenAI-compatible /v1/chat/completions).
//
// Ports entrypoints/openai/app.py + entrypoints/cli/runtime.py to a llama.cpp
// style process: model and engine are embedded in this binary; the socket layer
// speaks HTTP/1.1 and SSE. Pure routing logic lives in http_route_for_test()
// (no network), so the same code path is exercised by the non-socket tests.

#include "coffin/server.hpp"

#include "coffin/mm_prep.hpp"
#include "coffin/model.hpp"
#include "coffin/protocol.hpp"
#include "coffin/models/qwen35/qwen35.hpp"
#include "coffin/models/qwen4exp/qwen4exp.hpp"
#include "coffin/backend_registry.hpp"
#include "coffin/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace coffin {

namespace {

// Shared helpers

std::string served_name(const ServerConfig& cfg) {
  if (!cfg.served_model_name.empty()) return cfg.served_model_name;
  std::string d = cfg.model_dir;
  while (!d.empty() && (d.back() == '/' || d.back() == '\\')) d.pop_back();
  size_t p = d.find_last_of("/\\");
  return p == std::string::npos ? d : d.substr(p + 1);
}

std::string join(const std::vector<std::string>& parts, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out += sep;
    out += parts[i];
  }
  return out;
}

// OpenAI stop sequences: earliest complete occurrence truncates the output.
size_t find_stop_pos(const std::string& text, const std::vector<std::string>& stops) {
  size_t best = std::string::npos;
  for (const std::string& s : stops) {
    if (s.empty()) continue;
    size_t p = text.find(s);
    if (p != std::string::npos && (best == std::string::npos || p < best)) best = p;
  }
  return best;
}

// Bytes at the end of text that are a strict prefix of any stop sequence must be
// held back from streaming until the next token decides whether they complete.
size_t stop_prefix_holdback(const std::string& text, const std::vector<std::string>& stops) {
  size_t hold = 0;
  for (const std::string& s : stops) {
    if (s.size() <= 1) continue;
    size_t max_len = std::min(s.size() - 1, text.size());
    for (size_t len = max_len; len > 0; --len) {
      if (len <= hold) break;
      if (text.compare(text.size() - len, len, s, 0, len) == 0) {
        hold = len;
        break;
      }
    }
  }
  return hold;
}

// Tokenizer cache keyed by model directory. The engine is single-threaded and
// the server serialises requests through one accept loop, but the cache guard
// keeps the test entry point safe to call from anywhere.
std::mutex g_tok_mutex;
std::map<std::string, Tokenizer> g_tok_cache;

const Tokenizer* cached_tokenizer(const ServerConfig& cfg) {
  std::lock_guard<std::mutex> lk(g_tok_mutex);
  auto it = g_tok_cache.find(cfg.model_dir);
  if (it == g_tok_cache.end()) {
    Tokenizer tok = Tokenizer::load(cfg.model_dir);
    it = g_tok_cache.emplace(cfg.model_dir, std::move(tok)).first;
  }
  return &it->second;
}

struct ChatResult {
  ChatCompletionRequest req;
  std::vector<int> prompt_ids;
  std::vector<int> generated;
  ParsedOutput out;
  std::string finish_reason;
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int reasoning_tokens = 0;
  int cached_tokens = 0;   // prompt tokens served by the prefix cache (matched prefix)
  int status = 200;
};

ServerLimits limits_from_cfg(const ServerConfig& cfg) {
  ServerLimits l;
  l.max_images = cfg.max_images;
  l.max_image_bytes = cfg.max_image_bytes;
  l.max_image_total_bytes = cfg.max_image_total_bytes;
  l.max_decode_pixels = cfg.max_decode_pixels;
  l.image_min_pixels = cfg.image_min_pixels;
  l.image_max_pixels = cfg.image_max_pixels;
  return l;
}

struct PreparedChat {
  ChatCompletionRequest req;
  std::vector<int> prompt_ids;
  std::shared_ptr<const MMInput> mm;
  SamplingParams sp;
  bool think = false;
};

// Parses/validates one chat request and builds the prompt ids + sampling params.
// Returns false when the request itself is bad (err_out carries the message).
bool prepare_chat(const ServerConfig& cfg, LLMEngine* engine, const Tokenizer& tok,
                  const Json& body_json, PreparedChat* res, std::string* err_out,
                  int* status_out) {
  if (engine == nullptr) {
    if (err_out) *err_out = "engine is not available";
    if (status_out) *status_out = 500;
    return false;
  }

  ChatCompletionRequest req;
  try {
    req = ChatCompletionRequest::from_json(body_json);
  } catch (const std::exception& e) {
    if (err_out) *err_out = e.what();
    if (status_out) *status_out = 400;
    return false;
  }

  const ServerLimits limits = limits_from_cfg(cfg);
  ParsedRequest parsed;
  try {
    parsed = parse_request(body_json, limits);
  } catch (const std::exception& e) {
    if (err_out) *err_out = e.what();
    if (status_out) *status_out = 400;
    return false;
  }
  if (!parsed.error.empty()) {
    if (err_out) *err_out = parsed.error;
    if (status_out) *status_out = parsed.images.empty() ? 400 : 503;
    return false;
  }
  if (parsed.messages.empty()) {
    if (err_out) *err_out = "`messages` must be a non-empty array";
    if (status_out) *status_out = 400;
    return false;
  }

  // Qwen4's template rejects conflicting enable_thinking / reasoning_effort
  // combinations, so resolve them once here: effort=off means no <think>.
  bool think = req.enable_thinking || cfg.enable_thinking;
  std::string effort = req.reasoning_effort;
  if (!think) effort = "off";
  else if (effort == "off") think = false;
  else if (effort != "low" && effort != "high" && effort != "xhigh") effort.clear();

  std::vector<int> ids;
  if (tok.uses_qwen4_template()) {
    // Qwen4 path: the template returns both the rendered text and its token ids.
    auto rendered = tok.render_chat_template(parsed.messages, true, think, req.tools,
                                            effort, req.preserve_thinking);
    ids = rendered.token_ids;
    // Forced opener (tool_prefix) is encoded as a continuation of the prompt;
    // special tokens in the opener must be recognized.
    if (!req.opener.empty()) {
      std::vector<int> opener_ids = tok.encode(req.opener, false, true);
      ids.insert(ids.end(), opener_ids.begin(), opener_ids.end());
    }
  } else {
    // Legacy template: render text, then encode (special tokens allowed).
    std::string prompt = tok.apply_chat_template(parsed.messages, true, think, req.tools, effort);
    if (!req.opener.empty()) prompt = req.opener + prompt;
    ids = tok.encode(prompt, false);
  }
  if (ids.empty()) {
    if (err_out) *err_out = "empty prompt after tokenization";
    if (status_out) *status_out = 400;
    return false;
  }

  std::shared_ptr<const MMInput> mm;
  if (!parsed.images.empty()) {
    Model* m = engine->model();
    if (!cfg.vision) {
      if (err_out) *err_out = "this server was started with --no-vision: image inputs are disabled";
      if (status_out) *status_out = 503;
      return false;
    }
    Qwen35* q = dynamic_cast<Qwen35*>(m);
    Qwen4Exp* q4 = dynamic_cast<Qwen4Exp*>(m);
    const bool qwen35_vision = q && q->has_vision();
    const bool qwen4_vision = q4 && q4->has_vision();
    if (!qwen35_vision && !qwen4_vision) {
      if (err_out) *err_out = "this server cannot serve images (no vision tower was loaded; see --no-vision)";
      if (status_out) *status_out = 503;
      return false;
    }
    try {
      PreparedMM prepared = qwen35_vision
                                ? prepare_request_mm(parsed.images, *q, tok, ids, limits,
                                                     cfg.vision_int8)
                                : prepare_request_mm(parsed.images, *q4, tok, ids, limits,
                                                     cfg.vision_int8);
      mm = prepared.mm;
      ids = std::move(prepared.prompt_ids);
    } catch (const std::exception& e) {
      if (err_out) *err_out = e.what();
      if (status_out) *status_out = 400;
      return false;
    }
  }

  // 容量护栏：prompt + 生成必须落在上下文窗口 / KV 池容量之内，否则引擎跑到顶
  // 只能空转。prompt 已经放不下时直接 400；max_tokens 超出的部分夹到剩余额度。
  const EngineConfig& ec = engine->config();
  const int capacity = std::min(ec.max_seq, ec.num_blocks * ec.block_size);
  if (static_cast<int>(ids.size()) >= capacity) {
    if (err_out) {
      *err_out = "prompt too long: " + std::to_string(ids.size()) +
                 " tokens exceeds context capacity " + std::to_string(capacity) +
                 " (max_seq=" + std::to_string(ec.max_seq) + ", kv=" +
                 std::to_string(ec.num_blocks * ec.block_size) + ")";
    }
    if (status_out) *status_out = 400;
    return false;
  }

  SamplingParams sp;
  sp.temperature = req.temperature;
  sp.max_tokens = req.max_tokens > 0 ? req.max_tokens : cfg.default_max_tokens;
  {
    const int room = capacity - static_cast<int>(ids.size());
    if (sp.max_tokens > room) sp.max_tokens = std::max(1, room);
  }
  sp.ignore_eos = req.ignore_eos;
  sp.eos = std::set<int>(tok.eos_ids().begin(), tok.eos_ids().end());
  sp.top_p = req.top_p;
  sp.top_k = req.top_k;
  sp.min_p = req.min_p;
  sp.presence_penalty = req.presence_penalty;
  sp.frequency_penalty = req.frequency_penalty;
  sp.repetition_penalty = req.repetition_penalty;
  sp.no_repeat_ngram_size = req.no_repeat_ngram_size;
  sp.stop = req.stop;

  res->req = req;
  res->prompt_ids = std::move(ids);
  res->mm = mm;
  res->sp = sp;
  res->think = think;
  return true;
}

// Runs one chat completion through the engine (non-streaming). Returns false
// when the request itself is bad (err_out carries the message; status_out gets
// the HTTP status).
bool run_chat(const ServerConfig& cfg, LLMEngine* engine, const Tokenizer& tok,
              const Json& body_json, ChatResult* res, std::string* err_out, int* status_out) {
  PreparedChat pc;
  if (!prepare_chat(cfg, engine, tok, body_json, &pc, err_out, status_out)) return false;
  const ChatCompletionRequest& req = pc.req;
  const std::vector<int>& ids = pc.prompt_ids;
  const bool think = pc.think;

  Sequence* seq = engine->add_request(ids, pc.sp, pc.mm);
  std::vector<int> gen;
  bool stop_hit = false;
  try {
    engine->stream(seq, [&](int token) {
      gen.push_back(token);
      if (!stop_hit && !req.stop.empty()) {
        std::string cur = tok.decode(gen, false);
        if (find_stop_pos(cur, req.stop) != std::string::npos) {
          stop_hit = true;
          engine->abort(seq);
        }
      }
    });
  } catch (...) {
    engine->abort(seq);  // 别让半截序列占着 KV 块把后续请求也卡死
    throw;
  }

  // Keep structural tokens (<think>, <tool_call>, ...) in the text: Qwen4's
  // tokenizer lists them in added_tokens, so skip_special=true would strip the
  // very tags split_thinking/parse_model_output rely on.  <|im_end|> never
  // reaches `gen` because the engine filters the EOS token before appending.
  std::string text = tok.decode(gen, false);
  const size_t stop_pos = find_stop_pos(text, req.stop);
  if (stop_pos != std::string::npos) text.resize(stop_pos);
  ParsedOutput out = parse_model_output(text, req.tools);
  if (think && text.find("</think>") == std::string::npos) {
    // Generation hit max_tokens while still inside the prefilled <think> block.
    out.reasoning_content = out.content;
    out.content.clear();
  }

  // Engine stop reasons: "length" | "eos" | "timeout". OpenAI finish_reason:
  // length -> "length"; eos/timeout -> "stop".
  std::string finish = (seq->stop_reason == "length") ? "length" : "stop";
  if (!out.tool_calls.empty()) finish = "tool_calls";

  res->req = std::move(pc.req);
  res->prompt_ids = std::move(pc.prompt_ids);
  res->generated = std::move(gen);
  res->out = std::move(out);
  res->finish_reason = std::move(finish);
  res->prompt_tokens = static_cast<int>(res->prompt_ids.size());
  res->completion_tokens = seq->num_generated();
  res->reasoning_tokens = static_cast<int>(tok.encode(res->out.reasoning_content, false).size());
  res->cached_tokens = seq->matched;
  std::fprintf(stderr, "[req] prompt=%d cached=%d gen=%d finish=%s\n", res->prompt_tokens,
               res->cached_tokens, res->completion_tokens, res->finish_reason.c_str());
  res->status = 200;
  return true;
}

// Platform socket wrappers

#ifdef _WIN32
using socket_t = SOCKET;
const socket_t kInvalidSocket = INVALID_SOCKET;
#define COFFIN_CLOSESOCK closesocket
#else
using socket_t = int;
const socket_t kInvalidSocket = -1;
#define COFFIN_CLOSESOCK ::close
#endif

bool send_all(socket_t fd, const std::string& data) {
  size_t off = 0;
  while (off < data.size()) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;  // a client that hung up mid-SSE must not kill the server
#endif
    int n = send(fd, data.data() + off, static_cast<int>(data.size() - off), flags);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

const char* reason_phrase(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 500: return "Internal Server Error";
    default: return "OK";
  }
}

void write_json(socket_t fd, int status, const std::string& body) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason_phrase(status) << "\r\n";
  hdr << "Content-Type: application/json; charset=utf-8\r\n";
  hdr << "Content-Length: " << body.size() << "\r\n";
  hdr << "Connection: close\r\n";
  hdr << "Access-Control-Allow-Origin: *\r\n\r\n";
  send_all(fd, hdr.str());
  send_all(fd, body);
}

Json tool_call_delta(const ToolCall& c, int index) {
  Json fn = Json::object();
  fn["name"] = c.name;
  fn["arguments"] = c.arguments;
  Json tc = Json::object();
  tc["index"] = index;
  tc["id"] = c.id;
  tc["type"] = "function";
  tc["function"] = fn;
  return tc;
}

std::string build_sse_payload(const ServerConfig& cfg, const ChatResult& res) {
  std::ostringstream out;
  const std::string id = random_id("chatcmpl", 12);

  auto emit = [&](const Json& delta, const std::string* finish, const Json* usage) {
    Json chunk = make_chat_completion_chunk(id, served_name(cfg), delta, finish);
    if (usage != nullptr) chunk["usage"] = *usage;
    out << "data: " << chunk.dump() << "\n\n";
  };

  // Opening chunk: role only, empty content.
  Json role_delta = Json::object();
  role_delta["role"] = "assistant";
  role_delta["content"] = "";
  emit(role_delta, nullptr, nullptr);

  // Reasoning segment, then answer segment.
  if (!res.out.reasoning_content.empty()) {
    Json d = Json::object();
    d["reasoning_content"] = res.out.reasoning_content;
    emit(d, nullptr, nullptr);
  }
  if (!res.out.content.empty()) {
    Json d = Json::object();
    d["content"] = res.out.content;
    emit(d, nullptr, nullptr);
  }

  // 工具调用作为 delta 片段下发（累积后与非流式同一份调用）。
  if (!res.out.tool_calls.empty()) {
    Json d = Json::object();
    Json arr = Json::array();
    for (size_t i = 0; i < res.out.tool_calls.size(); ++i) {
      arr.push_back(tool_call_delta(res.out.tool_calls[i], static_cast<int>(i)));
    }
    d["tool_calls"] = arr;
    emit(d, nullptr, nullptr);
  }

  Json usage = make_usage(res.prompt_tokens, res.completion_tokens,
                          res.prompt_tokens + res.completion_tokens, res.reasoning_tokens,
                          res.cached_tokens);

  // 收尾块：finish_reason。include_usage 时用量单独挂一个无 choice 块。
  Json empty_delta = Json::object();
  if (res.req.include_usage) {
    emit(empty_delta, &res.finish_reason, nullptr);
    Json usage_chunk = Json::object();
    usage_chunk["id"] = id;
    usage_chunk["object"] = "chat.completion.chunk";
    usage_chunk["created"] = static_cast<int64_t>(std::time(nullptr));
    usage_chunk["model"] = served_name(cfg);
    usage_chunk["choices"] = Json::array();
    usage_chunk["usage"] = usage;
    out << "data: " << usage_chunk.dump() << "\n\n";
  } else {
    emit(empty_delta, &res.finish_reason, &usage);
  }

  out << "data: [DONE]\n\n";
  return out.str();
}

[[maybe_unused]] void write_sse(socket_t fd, const ServerConfig& cfg, const ChatResult& res) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 200 OK\r\n";
  hdr << "Content-Type: text/event-stream; charset=utf-8\r\n";
  hdr << "Cache-Control: no-cache\r\n";
  hdr << "Connection: close\r\n";
  hdr << "Access-Control-Allow-Origin: *\r\n\r\n";
  send_all(fd, hdr.str());
  send_all(fd, build_sse_payload(cfg, res));
}

// ---------------------------------------------------------------------------
// Incremental SSE: each token is folded into the decoded text and flushed to
// the socket as soon as the engine samples it (headers go out before prefill,
// so the client sees the 200 + role chunk immediately and then token deltas).
// ---------------------------------------------------------------------------

std::string lstrip_ws(const std::string& s) {
  size_t i = 0;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  return s.substr(i);
}
std::string rstrip_ws(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && std::isspace(static_cast<unsigned char>(s[n - 1]))) --n;
  return s.substr(0, n);
}

struct StreamDelta {
  std::string reasoning;
  std::string content;
  std::vector<ToolCall> tool_calls;
};

// Routes incrementally decoded text into reasoning / answer / tool-call
// segments.  Holds back a trailing partial tag (split across tokens) so
// "</think>" or "<tool_call>" never leaks into the visible text; complete
// <tool_call>...</tool_call> blocks are parsed with the same
// parse_model_output() the non-streaming path uses.
class StreamSegmenter {
 public:
  StreamSegmenter(bool think_open, const std::vector<Json>& tools)
      : phase_(think_open ? 0 : 1), tools_(tools) {}

  StreamDelta push(const std::string& delta) {
    StreamDelta out;
    pending_ += delta;
    drain(out);
    return out;
  }
  StreamDelta finish() {
    StreamDelta out;
    if (phase_ == 2 && !pending_.empty()) {  // unterminated <tool_call>: same as parse_model_output
      flush_tool(pending_, out);
      pending_.clear();
    }
    if (!pending_.empty()) {
      if (phase_ == 0) out.reasoning += pending_;
      else if (phase_ == 1) out.content += pending_;
      pending_.clear();
    }
    return out;
  }

 private:
  static size_t partial_tag_suffix(const std::string& s, const std::string& tag) {
    size_t maxk = s.size() < tag.size() - 1 ? s.size() : tag.size() - 1;
    for (size_t k = maxk; k >= 1; --k) {
      if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
  }
  void flush_tool(const std::string& body, StreamDelta& out) {
    ParsedOutput po = parse_model_output("<tool_call>" + body + "</tool_call>", tools_);
    for (const ToolCall& c : po.tool_calls) out.tool_calls.push_back(c);
  }
  void drain(StreamDelta& out) {
    static const std::string kThinkClose = "</think>";
    static const std::string kToolOpen = "<tool_call>";
    static const std::string kToolClose = "</tool_call>";
    while (true) {
      if (phase_ == 0) {  // reasoning (prompt already opened <think>)
        size_t i = pending_.find(kThinkClose);
        if (i != std::string::npos) {
          out.reasoning += pending_.substr(0, i);
          pending_.erase(0, i + kThinkClose.size());
          phase_ = 1;
          continue;
        }
        size_t hold = partial_tag_suffix(pending_, kThinkClose);
        size_t n = pending_.size() - hold;
        out.reasoning += pending_.substr(0, n);
        pending_.erase(0, n);
        return;
      }
      if (phase_ == 1) {  // visible answer
        size_t i = pending_.find(kToolOpen);
        if (i != std::string::npos) {
          out.content += pending_.substr(0, i);
          pending_.erase(0, i + kToolOpen.size());
          phase_ = 2;
          continue;
        }
        size_t hold = partial_tag_suffix(pending_, kToolOpen);
        size_t n = pending_.size() - hold;
        out.content += pending_.substr(0, n);
        pending_.erase(0, n);
        return;
      }
      // phase_ == 2: inside <tool_call>, wait for the closing tag
      size_t j = pending_.find(kToolClose);
      if (j == std::string::npos) return;
      std::string block = pending_.substr(0, j);
      pending_.erase(0, j + kToolClose.size());
      flush_tool(block, out);
      phase_ = 1;
    }
  }

  int phase_;  // 0 = reasoning, 1 = answer, 2 = inside <tool_call>
  std::string pending_;
  const std::vector<Json>& tools_;
};

// Streaming chat completion: writes the SSE response directly on `fd`.
void run_chat_stream(const ServerConfig& cfg, LLMEngine* engine, const Tokenizer& tok,
                     const Json& body_json, socket_t fd) {
  PreparedChat pc;
  std::string err;
  int status = 400;
  if (!prepare_chat(cfg, engine, tok, body_json, &pc, &err, &status)) {
    write_json(fd, status, make_error_response(err.empty() ? "invalid request" : err).dump());
    return;
  }
  const std::string id = random_id("chatcmpl", 12);
  {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n";
    hdr << "Content-Type: text/event-stream; charset=utf-8\r\n";
    hdr << "Cache-Control: no-cache\r\n";
    hdr << "X-Accel-Buffering: no\r\n";
    hdr << "Connection: close\r\n";
    hdr << "Access-Control-Allow-Origin: *\r\n\r\n";
    if (!send_all(fd, hdr.str())) return;
  }

  bool alive = true;
  auto send_raw = [&](const std::string& s) {
    if (alive && !send_all(fd, s)) alive = false;
  };
  auto emit = [&](const Json& delta, const std::string* finish, const Json* usage) {
    Json chunk = make_chat_completion_chunk(id, served_name(cfg), delta, finish);
    if (usage != nullptr) chunk["usage"] = *usage;
    send_raw("data: " + chunk.dump() + "\n\n");
  };
  {
    Json d = Json::object();
    d["role"] = "assistant";
    d["content"] = "";
    emit(d, nullptr, nullptr);
  }

  StreamSegmenter seg(pc.think, pc.req.tools);
  std::string reasoning_all, content_all;
  std::vector<ToolCall> tool_calls;
  int tool_index = 0;
  bool first_reasoning = true, first_content = true;
  auto drain = [&](StreamDelta& so) {
    if (!so.reasoning.empty()) {
      reasoning_all += so.reasoning;
      std::string t = first_reasoning ? lstrip_ws(so.reasoning) : so.reasoning;
      first_reasoning = false;
      if (!t.empty()) {
        Json d = Json::object();
        d["reasoning_content"] = t;
        emit(d, nullptr, nullptr);
      }
    }
    if (!so.content.empty()) {
      content_all += so.content;
      std::string t = first_content ? lstrip_ws(so.content) : so.content;
      first_content = false;
      if (!t.empty()) {
        Json d = Json::object();
        d["content"] = t;
        emit(d, nullptr, nullptr);
      }
    }
    for (const ToolCall& c : so.tool_calls) {
      tool_calls.push_back(c);
      Json d = Json::object();
      Json arr = Json::array();
      arr.push_back(tool_call_delta(c, tool_index++));
      d["tool_calls"] = arr;
      emit(d, nullptr, nullptr);
    }
  };

  Sequence* seq = engine->add_request(pc.prompt_ids, pc.sp, pc.mm);
  std::vector<int> gen;
  std::string prev_text;
  bool stop_hit = false;
  size_t stop_limit = std::string::npos;
  auto on_token = [&](int token) {
    gen.push_back(token);
    // 客户端断了：跳出前先 abort —— 引擎立刻停掉这条序列、归还 KV 块，而不是
    // 埋头把整段生成跑完（之前客户端 aborted 后服务端还多算了 90 秒）。
    if (!alive) {
      engine->abort(seq);
      return;
    }
    if (stop_hit) return;
    // Decode the whole generation so far: byte-level BPE decoding is
    // prefix-stable.  A multi-byte UTF-8 character can be split across tokens
    // (raw byte pieces); hold back an incomplete trailing sequence so every SSE
    // chunk is valid UTF-8 on its own (clients decode line by line).
    std::string text = tok.decode(gen, false);
    size_t limit = text.size();
    if (!pc.req.stop.empty()) {
      const size_t pos = find_stop_pos(text, pc.req.stop);
      if (pos != std::string::npos) {
        stop_hit = true;
        stop_limit = pos;
        limit = pos;
        engine->abort(seq);
      } else {
        // Hold back a trailing partial stop sequence instead of streaming it.
        const size_t hb = stop_prefix_holdback(text, pc.req.stop);
        limit = limit > hb ? limit - hb : 0;
      }
    }
    size_t hold = 0;
    {
      size_t n = limit;
      size_t k = n;
      while (k > 0 && (static_cast<unsigned char>(text[k - 1]) & 0xC0) == 0x80) --k;
      if (k > 0) {
        unsigned char lead = static_cast<unsigned char>(text[k - 1]);
        size_t need = 1;
        if ((lead & 0x80) != 0) {
          if ((lead & 0xE0) == 0xC0) need = 2;
          else if ((lead & 0xF0) == 0xE0) need = 3;
          else if ((lead & 0xF8) == 0xF0) need = 4;
        }
        size_t have = n - (k - 1);
        if (have < need) hold = have;
      }
    }
    const size_t usable = limit - hold;
    if (usable <= prev_text.size()) return;
    std::string delta = text.substr(prev_text.size(), usable - prev_text.size());
    prev_text = text.substr(0, usable);
    StreamDelta so = seg.push(delta);
    drain(so);
    if (!alive) engine->abort(seq);
  };
  try {
    engine->stream(seq, on_token);
  } catch (const std::exception& e) {
    engine->abort(seq);
    std::fprintf(stderr, "[req] stream failed: %s\n", e.what());
    return;
  }
  if (!alive) {
    const int ptoks = static_cast<int>(pc.prompt_ids.size());
    std::fprintf(stderr, "[req] prompt=%d gen=%d finish=abort stream=1 (client disconnected)\n",
                 ptoks, static_cast<int>(gen.size()));
    return;
  }
  StreamDelta tail;
  {
    // flush any bytes still held back (e.g. max_tokens cut a UTF-8 char)
    std::string text = tok.decode(gen, false);
    if (stop_hit) {
      text.resize(stop_limit);
    } else if (!pc.req.stop.empty()) {
      const size_t pos = find_stop_pos(text, pc.req.stop);
      if (pos != std::string::npos) text.resize(pos);
    }
    if (text.size() > prev_text.size()) {
      StreamDelta so = seg.push(text.substr(prev_text.size()));
      drain(so);
      prev_text = text;
    }
  }
  tail = seg.finish();
  drain(tail);

  std::string finish = (seq->stop_reason == "length") ? "length" : "stop";
  if (!tool_calls.empty()) finish = "tool_calls";
  int prompt_tokens = static_cast<int>(pc.prompt_ids.size());
  int completion_tokens = static_cast<int>(gen.size());
  int reasoning_tokens = static_cast<int>(tok.encode(rstrip_ws(reasoning_all), false).size());
  int cached_tokens = seq->matched;
  Json usage = make_usage(prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                          reasoning_tokens, cached_tokens);
  Json empty_delta = Json::object();
  if (pc.req.include_usage) {
    emit(empty_delta, &finish, nullptr);
    Json usage_chunk = Json::object();
    usage_chunk["id"] = id;
    usage_chunk["object"] = "chat.completion.chunk";
    usage_chunk["created"] = static_cast<int64_t>(std::time(nullptr));
    usage_chunk["model"] = served_name(cfg);
    usage_chunk["choices"] = Json::array();
    usage_chunk["usage"] = usage;
    send_raw("data: " + usage_chunk.dump() + "\n\n");
  } else {
    emit(empty_delta, &finish, &usage);
  }
  send_raw("data: [DONE]\n\n");
  std::fprintf(stderr, "[req] prompt=%d cached=%d gen=%d finish=%s stream=1\n", prompt_tokens,
               cached_tokens, completion_tokens, finish.c_str());
}

// Reads one HTTP/1.1 request off the connection and writes the response.
void handle_connection(socket_t fd, LLMEngine& engine, const ServerConfig& cfg) {
  std::string buf;
  char chunk[4096];

  while (buf.find("\r\n\r\n") == std::string::npos &&
         buf.find("\n\n") == std::string::npos) {
    int n = recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) return;
    buf.append(chunk, static_cast<size_t>(n));
    if (buf.size() > (1u << 20)) return;  // oversized header: drop the connection
  }

  std::string headers, body;
  size_t sep = buf.find("\r\n\r\n");
  if (sep != std::string::npos) {
    headers = buf.substr(0, sep);
    body = buf.substr(sep + 4);
  } else {
    sep = buf.find("\n\n");
    headers = buf.substr(0, sep);
    body = buf.substr(sep + 2);
  }

  std::istringstream hs(headers);
  std::string line;
  if (!std::getline(hs, line)) return;
  if (!line.empty() && line.back() == '\r') line.pop_back();

  std::istringstream rs(line);
  std::string method, target, version;
  if (!(rs >> method >> target >> version)) return;

  std::string path = target;
  size_t q = path.find('?');
  if (q != std::string::npos) path.erase(q);

  std::map<std::string, std::string> hmap;
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) break;
    size_t c = line.find(':');
    if (c == std::string::npos) continue;
    std::string k = line.substr(0, c);
    std::string v = line.substr(c + 1);
    for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    size_t a = v.find_first_not_of(" \t");
    if (a != std::string::npos) v = v.substr(a);
    hmap[k] = v;
  }

  int content_length = 0;
  auto cl = hmap.find("content-length");
  if (cl != hmap.end()) content_length = std::atoi(cl->second.c_str());
  while (static_cast<int>(body.size()) < content_length) {
    int n = recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) break;
    body.append(chunk, static_cast<size_t>(n));
  }
  if (static_cast<int>(body.size()) > content_length) body.resize(content_length);

  std::string p = path;
  while (!p.empty() && p.back() == '/') p.pop_back();

  if (method == "GET" && (p == "/health" || p == "/v1/models")) {
    int status = 200;
    std::string resp = http_route_for_test(method, path, body, &engine, cfg, &status);
    write_json(fd, status, resp);
    return;
  }

  if (p == "/v1/chat/completions") {
    if (method != "POST") {
      write_json(fd, 405, make_error_response("method not allowed: use POST").dump());
      return;
    }
    Json body_json;
    try {
      body_json = Json::parse(body.empty() ? "{}" : body);
    } catch (const std::exception&) {
      write_json(fd, 400, make_error_response("bad request body").dump());
      return;
    }
    const Tokenizer* tok = nullptr;
    try {
      tok = cached_tokenizer(cfg);
    } catch (const std::exception&) {
      write_json(fd, 400, make_error_response("tokenizer unavailable").dump());
      return;
    }
    if (body_json.get_bool("stream", false)) {
      run_chat_stream(cfg, &engine, *tok, body_json, fd);
      return;
    }
    ChatResult res;
    std::string err;
    int status = 400;
    if (!run_chat(cfg, &engine, *tok, body_json, &res, &err, &status)) {
      write_json(fd, status, make_error_response(err.empty() ? "invalid request" : err).dump());
      return;
    }
    {
      const std::string id = random_id("chatcmpl", 12);
      Json resp = make_chat_completion(id, served_name(cfg), res.out, res.finish_reason,
                                       res.prompt_tokens, res.completion_tokens,
                                       res.reasoning_tokens, res.cached_tokens);
      write_json(fd, 200, resp.dump());
    }
    return;
  }

  write_json(fd, 404, make_error_response("no route " + path).dump());
}

std::atomic<bool> g_stop{false};

#ifdef _WIN32
BOOL WINAPI coffin_ctrl_handler(DWORD) {
  g_stop.store(true);
  return TRUE;
}
#else
void coffin_sig_handler(int) {
  g_stop.store(true);
}
#endif

}  // namespace

// Public interface

EngineConfig ServerConfig::to_engine_config() const {
  EngineConfig ec;
  ec.model_dir = model_dir;
  ec.architecture = architecture;
  ec.max_seq = max_seq;
  ec.quant = quant;
  ec.prefix_cache = prefix_cache;
  ec.disk_cache_dir = disk_cache_dir;
  ec.disk_cache_ttl_hours = disk_cache_ttl_hours;
  ec.disk_cache_max_gb = disk_cache_max_gb;
  ec.block_size = block_size;
  ec.num_blocks = num_blocks;
  ec.snapshots = snapshots;
  ec.max_state_snapshots = max_state_snapshots;
  ec.snapshot_interval = snapshot_interval;
  ec.chunk = prefill_quantum;
  ec.prefill_quantum = prefill_quantum;
  ec.max_num_seqs = max_num_seqs;
  ec.max_num_batched_tokens = max_num_batched_tokens;
  ec.spec_k = spec_k;
  ec.max_seconds = max_seconds;
  ec.finalize();
  return ec;
}

std::string http_route_for_test(const std::string& method, const std::string& path,
                                const std::string& body, LLMEngine* engine,
                                const ServerConfig& cfg, int* status_out) {
  int status = 200;
  std::string resp;

  std::string p = path;
  size_t q = p.find('?');
  if (q != std::string::npos) p.erase(q);
  while (!p.empty() && p.back() == '/') p.pop_back();

  auto not_found = [&]() {
    status = 404;
    resp = make_error_response("no route " + path).dump();
  };

  if (method == "GET") {
    if (p == "/health") {
      Json j = Json::object();
      j["status"] = "ok";
      resp = j.dump();
    } else if (p == "/v1/models") {
      Json data = Json::object();
      data["id"] = served_name(cfg);
      data["object"] = "model";
      data["created"] = static_cast<int64_t>(std::time(nullptr));
      data["owned_by"] = "coffin-engine";
      Json arr = Json::array();
      arr.push_back(data);
      Json j = Json::object();
      j["object"] = "list";
      j["data"] = arr;
      resp = j.dump();
    } else if (p == "/v1/chat/completions") {
      status = 405;
      resp = make_error_response("method not allowed: use POST").dump();
    } else {
      not_found();
    }
  } else if (p == "/v1/chat/completions") {
    if (method != "POST") {
      status = 405;
      resp = make_error_response("method not allowed: use POST").dump();
    } else {
      Json body_json;
      bool bad = false;
      try {
        body_json = Json::parse(body.empty() ? "{}" : body);
      } catch (const std::exception& e) {
        status = 400;
        resp = make_error_response(std::string("bad request body: ") + e.what()).dump();
        bad = true;
      }

      const Tokenizer* tok = nullptr;
      if (!bad) {
        try {
          tok = cached_tokenizer(cfg);
        } catch (const std::exception& e) {
          status = 400;
          resp = make_error_response(std::string("tokenizer unavailable: ") + e.what()).dump();
          bad = true;
        }
      }

      if (!bad) {
        ChatResult res;
        std::string err;
        int status_chat = 400;
        if (!run_chat(cfg, engine, *tok, body_json, &res, &err, &status_chat)) {
          status = status_chat;
          resp = make_error_response(err.empty() ? "invalid request" : err).dump();
        } else if (body_json.get_bool("stream", false)) {
          resp = build_sse_payload(cfg, res);
          status = 200;
        } else {
          const std::string id = random_id("chatcmpl", 12);
          resp = make_chat_completion(id, served_name(cfg), res.out, res.finish_reason,
                                      res.prompt_tokens, res.completion_tokens,
                                      res.reasoning_tokens, res.cached_tokens).dump();
          status = 200;
        }
      }
    }
  } else {
    not_found();
  }

  if (status_out) *status_out = status;
  return resp;
}

int run_server(const ServerConfig& cfg) {
  const std::string backend = cfg.backend.empty() ? default_backend_name() : cfg.backend;
  std::string backend_err;
  if (!select_backend(backend, &backend_err)) {
    std::cerr << "[server] backend '" << backend << "' unavailable: " << backend_err << "\n";
    std::cerr << "[server] available backends: "
              << join(available_backends(), ", ") << "\n";
    return 1;
  }

  // 并行拓扑：显式 ServerConfig 优先；若仍是全默认则回退读取环境变量。
  ParallelConfig pc = cfg.parallel;
  if (pc.tp == 1 && pc.ep == 1 && pc.pp == 1 && pc.rank == 0 && pc.world == 1) {
    pc = parallel_config_from_env();
  }
  try {
    pc.validate();
  } catch (const std::exception& e) {
    std::cerr << "[server] invalid parallel configuration: " << e.what() << "\n";
    return 1;
  }

  std::unique_ptr<Model> model;
  try {
    model = create_model(cfg.model_dir, cfg.max_seq, cfg.quant,
                         std::max(1, cfg.max_num_seqs), cfg.architecture, pc);
  } catch (const std::exception& e) {
    std::cerr << "[server] failed to load model: " << e.what() << "\n";
    return 1;
  }

  LLMEngine engine(cfg.to_engine_config(), std::move(model));
  engine.build();

#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    std::cerr << "[server] WSAStartup failed\n";
    return 1;
  }
#endif

  socket_t listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd == kInvalidSocket) {
    std::cerr << "[server] socket() failed\n";
#ifdef _WIN32
    WSACleanup();
#endif
    return 1;
  }

  int one = 1;
  setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one),
             sizeof(one));

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
  if (cfg.host.empty() || cfg.host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);
  }

  if (bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::cerr << "[server] bind(" << cfg.host << ":" << cfg.port << ") failed\n";
    COFFIN_CLOSESOCK(listen_fd);
#ifdef _WIN32
    WSACleanup();
#endif
    return 1;
  }
  if (listen(listen_fd, 16) < 0) {
    std::cerr << "[server] listen() failed\n";
    COFFIN_CLOSESOCK(listen_fd);
#ifdef _WIN32
    WSACleanup();
#endif
    return 1;
  }

#ifdef _WIN32
  SetConsoleCtrlHandler(coffin_ctrl_handler, TRUE);
#else
  signal(SIGINT, coffin_sig_handler);
  signal(SIGTERM, coffin_sig_handler);
#endif

  std::cout << "coffin.cpp OpenAI-compatible server\n";
  std::cout << "  model: " << served_name(cfg) << "\n";
  std::cout << "  backend: " << backend << "\n";
  std::cout << "  listen: " << cfg.host << ":" << cfg.port << "\n";
  std::cout.flush();

  while (!g_stop.load()) {
    sockaddr_in client;
#ifdef _WIN32
    int clen = static_cast<int>(sizeof(client));
#else
    socklen_t clen = static_cast<socklen_t>(sizeof(client));
#endif
    socket_t fd = accept(listen_fd, reinterpret_cast<sockaddr*>(&client), &clen);
    if (fd == kInvalidSocket) {
#ifdef _WIN32
      if (WSAGetLastError() == WSAEINTR) continue;
#else
      if (errno == EINTR) continue;
#endif
      break;
    }
    try {
      handle_connection(fd, engine, cfg);
    } catch (const std::exception& e) {
      // One bad request (engine error, broken pipe...) must never take the
      // whole server down with it.
      std::fprintf(stderr, "[server] request failed: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "[server] request failed: unknown error\n");
    }
    COFFIN_CLOSESOCK(fd);
  }

  std::cout << "\n[server] shutting down\n";
  COFFIN_CLOSESOCK(listen_fd);
#ifdef _WIN32
  WSACleanup();
#endif
  return 0;
}

}  // namespace coffin
