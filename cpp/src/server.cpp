// Coffin.cpp -- built-in HTTP server (OpenAI-compatible /v1/chat/completions).
//
// Ports entrypoints/openai/app.py + entrypoints/cli/runtime.py to a llama.cpp
// style process: model and engine are embedded in this binary; the socket layer
// speaks HTTP/1.1 and SSE. Pure routing logic lives in http_route_for_test()
// (no network), so the same code path is exercised by the non-socket tests.

#include "coffin/server.hpp"

#include "coffin/model.hpp"
#include "coffin/protocol.hpp"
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

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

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
};

// Runs one chat completion through the engine. Returns false when the request
// itself is bad (err_out carries the 400 message); engine failures propagate.
bool run_chat(const ServerConfig& cfg, LLMEngine* engine, const Tokenizer& tok,
              const Json& body_json, ChatResult* res, std::string* err_out) {
  if (engine == nullptr) {
    if (err_out) *err_out = "engine is not available";
    return false;
  }

  ChatCompletionRequest req;
  try {
    req = ChatCompletionRequest::from_json(body_json);
  } catch (const std::exception& e) {
    if (err_out) *err_out = e.what();
    return false;
  }
  if (req.messages.empty()) {
    if (err_out) *err_out = "`messages` must be a non-empty array";
    return false;
  }

  const bool think = req.enable_thinking || cfg.enable_thinking;
  const std::string prompt = tok.apply_chat_template(req.messages, true, think, req.tools);
  std::vector<int> ids = tok.encode(prompt, true);
  if (ids.empty()) {
    if (err_out) *err_out = "empty prompt after tokenization";
    return false;
  }

  SamplingParams sp;
  sp.temperature = req.temperature;
  sp.max_tokens = req.max_tokens > 0 ? req.max_tokens : cfg.default_max_tokens;
  sp.ignore_eos = req.ignore_eos;
  sp.eos = std::set<int>(tok.eos_ids().begin(), tok.eos_ids().end());
  sp.top_p = req.top_p;
  sp.top_k = req.top_k;
  sp.presence_penalty = req.presence_penalty;

  Sequence* seq = engine->add_request(ids, sp);
  // The engine is single-threaded: step() calls are serialised here.
  while (!seq->finished()) {
    std::vector<EngineEvent> events = engine->step();
    (void)events;
  }

  std::vector<int> gen(seq->token_ids.begin() + seq->num_prompt_tokens,
                       seq->token_ids.end());
  const std::string text = tok.decode(gen, true);
  ParsedOutput out = parse_model_output(text, req.tools);

  // Engine stop reasons: "length" | "eos" | "timeout". OpenAI finish_reason:
  // length -> "length"; eos/timeout -> "stop".
  std::string finish = (seq->stop_reason == "length") ? "length" : "stop";

  res->req = std::move(req);
  res->prompt_ids = std::move(ids);
  res->generated = std::move(gen);
  res->out = std::move(out);
  res->finish_reason = std::move(finish);
  res->prompt_tokens = static_cast<int>(res->prompt_ids.size());
  res->completion_tokens = seq->num_generated();
  return true;
}

// ---------------------------------------------------------------------------
// Platform socket wrappers
// ---------------------------------------------------------------------------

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

void emit_sse_chunk(socket_t fd, const std::string& id, const ServerConfig& cfg,
                    const Json& delta, const std::string* finish, const Json* usage) {
  Json chunk = make_chat_completion_chunk(id, served_name(cfg), delta, finish);
  if (usage != nullptr) chunk["usage"] = *usage;
  const std::string frame = "data: " + chunk.dump() + "\n\n";
  send_all(fd, frame);
}

void write_sse(socket_t fd, const ServerConfig& cfg, const ChatResult& res) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 200 OK\r\n";
  hdr << "Content-Type: text/event-stream; charset=utf-8\r\n";
  hdr << "Cache-Control: no-cache\r\n";
  hdr << "Connection: close\r\n";
  hdr << "Access-Control-Allow-Origin: *\r\n\r\n";
  send_all(fd, hdr.str());

  const std::string id = random_id("chatcmpl", 12);

  // Opening chunk: role only, empty content.
  Json role_delta = Json::object();
  role_delta["role"] = "assistant";
  role_delta["content"] = "";
  emit_sse_chunk(fd, id, cfg, role_delta, nullptr, nullptr);

  // Reasoning segment, then answer segment.
  if (!res.out.reasoning_content.empty()) {
    Json d = Json::object();
    d["reasoning_content"] = res.out.reasoning_content;
    emit_sse_chunk(fd, id, cfg, d, nullptr, nullptr);
  }
  if (!res.out.content.empty()) {
    Json d = Json::object();
    d["content"] = res.out.content;
    emit_sse_chunk(fd, id, cfg, d, nullptr, nullptr);
  }

  // Final chunk: empty delta carrying finish_reason, plus usage.
  Json usage = make_usage(res.prompt_tokens, res.completion_tokens,
                          res.prompt_tokens + res.completion_tokens);
  Json empty_delta = Json::object();
  emit_sse_chunk(fd, id, cfg, empty_delta, &res.finish_reason, &usage);

  send_all(fd, "data: [DONE]\n\n");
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
    if (!run_chat(cfg, &engine, *tok, body_json, &res, &err)) {
      write_json(fd, 400, make_error_response(err.empty() ? "invalid request" : err).dump());
      return;
    }
    if (body_json.get_bool("stream", false)) {
      write_sse(fd, cfg, res);
    } else {
      const std::string id = random_id("chatcmpl", 12);
      Json resp = make_chat_completion(id, served_name(cfg), res.out, res.finish_reason,
                                       res.prompt_tokens, res.completion_tokens);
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

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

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
        if (!run_chat(cfg, engine, *tok, body_json, &res, &err)) {
          status = 400;
          resp = make_error_response(err.empty() ? "invalid request" : err).dump();
        } else {
          const std::string id = random_id("chatcmpl", 12);
          resp = make_chat_completion(id, served_name(cfg), res.out, res.finish_reason,
                                      res.prompt_tokens, res.completion_tokens).dump();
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

  // 并行拓扑：环境变量为底，ServerConfig 显式值覆盖。
  ParallelConfig pc = parallel_config_from_env();
  pc.tp = cfg.parallel.tp;
  pc.ep = cfg.parallel.ep;
  pc.pp = cfg.parallel.pp;
  pc.rank = cfg.parallel.rank;
  pc.world = cfg.parallel.world;
  try {
    pc.validate();
  } catch (const std::exception& e) {
    std::cerr << "[server] invalid parallel configuration: " << e.what() << "\n";
    return 1;
  }

  std::unique_ptr<Model> model;
  try {
    model = create_model(cfg.model_dir, cfg.max_seq, cfg.quant, 1, cfg.architecture, pc);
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
