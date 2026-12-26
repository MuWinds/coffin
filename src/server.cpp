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
#include "coffin/backend_registry.hpp"
#include "coffin/tokenizer.hpp"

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

// Runs one chat completion through the engine. Returns false when the request
// itself is bad (err_out carries the message; status_out gets the HTTP status).
bool run_chat(const ServerConfig& cfg, LLMEngine* engine, const Tokenizer& tok,
              const Json& body_json, ChatResult* res, std::string* err_out, int* status_out) {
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

  const bool think = req.enable_thinking || cfg.enable_thinking;
  std::string prompt = tok.apply_chat_template(parsed.messages, true, think, req.tools);
  if (!req.opener.empty()) prompt = req.opener + prompt;

  std::vector<int> ids = tok.encode(prompt, true);
  if (ids.empty()) {
    if (err_out) *err_out = "empty prompt after tokenization";
    if (status_out) *status_out = 400;
    return false;
  }

  std::shared_ptr<const MMInput> mm;
  if (!parsed.images.empty()) {
    Model* m = engine->model();
    Qwen35* q = dynamic_cast<Qwen35*>(m);
    if (!cfg.vision) {
      if (err_out) *err_out = "this server was started with --no-vision: image inputs are disabled";
      if (status_out) *status_out = 503;
      return false;
    }
    if (!q || !q->has_vision()) {
      if (err_out) *err_out = "this server cannot serve images (no vision tower was loaded; see --no-vision)";
      if (status_out) *status_out = 503;
      return false;
    }
    try {
      PreparedMM prepared = prepare_request_mm(parsed.images, *q, tok, ids, limits, cfg.vision_int8);
      mm = prepared.mm;
      ids = std::move(prepared.prompt_ids);
    } catch (const std::exception& e) {
      if (err_out) *err_out = e.what();
      if (status_out) *status_out = 400;
      return false;
    }
  }

  SamplingParams sp;
  sp.temperature = req.temperature;
  sp.max_tokens = req.max_tokens > 0 ? req.max_tokens : cfg.default_max_tokens;
  sp.ignore_eos = req.ignore_eos;
  sp.eos = std::set<int>(tok.eos_ids().begin(), tok.eos_ids().end());
  sp.top_p = req.top_p;
  sp.top_k = req.top_k;
  sp.presence_penalty = req.presence_penalty;

  Sequence* seq = engine->add_request(ids, sp, mm);
  std::vector<int> gen;
  engine->stream(seq, [&gen](int token) { gen.push_back(token); });

  const std::string text = tok.decode(gen, true);
  ParsedOutput out = parse_model_output(text, req.tools);

  // Engine stop reasons: "length" | "eos" | "timeout". OpenAI finish_reason:
  // length -> "length"; eos/timeout -> "stop".
  std::string finish = (seq->stop_reason == "length") ? "length" : "stop";
  if (!out.tool_calls.empty()) finish = "tool_calls";

  res->req = std::move(req);
  res->prompt_ids = std::move(ids);
  res->generated = std::move(gen);
  res->out = std::move(out);
  res->finish_reason = std::move(finish);
  res->prompt_tokens = static_cast<int>(res->prompt_ids.size());
  res->completion_tokens = seq->num_generated();
  res->reasoning_tokens = static_cast<int>(tok.encode(out.reasoning_content, true).size());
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
    int n = send(fd, data.data() + off, static_cast<int>(data.size() - off), 0);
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
                          res.prompt_tokens + res.completion_tokens, res.reasoning_tokens);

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

void write_sse(socket_t fd, const ServerConfig& cfg, const ChatResult& res) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 200 OK\r\n";
  hdr << "Content-Type: text/event-stream; charset=utf-8\r\n";
  hdr << "Cache-Control: no-cache\r\n";
  hdr << "Connection: close\r\n";
  hdr << "Access-Control-Allow-Origin: *\r\n\r\n";
  send_all(fd, hdr.str());
  send_all(fd, build_sse_payload(cfg, res));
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
    ChatResult res;
    std::string err;
    int status = 400;
    if (!run_chat(cfg, &engine, *tok, body_json, &res, &err, &status)) {
      write_json(fd, status, make_error_response(err.empty() ? "invalid request" : err).dump());
      return;
    }
    if (body_json.get_bool("stream", false)) {
      write_sse(fd, cfg, res);
    } else {
      const std::string id = random_id("chatcmpl", 12);
      Json resp = make_chat_completion(id, served_name(cfg), res.out, res.finish_reason,
                                       res.prompt_tokens, res.completion_tokens,
                                       res.reasoning_tokens);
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
  ec.block_size = block_size;
  ec.num_blocks = num_blocks;
  ec.snapshots = snapshots;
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
                                      res.reasoning_tokens).dump();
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
    handle_connection(fd, engine, cfg);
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
