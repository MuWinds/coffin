// Coffin.cpp -- built-in HTTP server (OpenAI-compatible /v1/chat/completions).
#pragma once

#include "coffin/engine.hpp"
#include "coffin/parallel.hpp"

#include <string>

namespace coffin {

struct ServerConfig {
  std::string model_dir;
  std::string architecture;
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string served_model_name;   // defaults to the model directory name
  std::string backend;             // "" -> default_backend_name() (COFFIN_BACKEND / cpu)

  // Engine wiring
  int max_seq = 4096;
  bool quant = true;
  bool prefix_cache = true;
  std::string disk_cache_dir;          // 非空 -> 持久化前缀缓存落盘（跨重启命中）
  double disk_cache_ttl_hours = 72.0;  // 磁盘缓存条目 TTL（默认 72h）
  double disk_cache_max_gb = 16.0;     // 磁盘缓存占用上限（超出淘汰最旧条目）
  int num_blocks = -1;
  int block_size = 64;
  int snapshots = 8;
  int max_state_snapshots = 32;
  int snapshot_interval = 2048;
  int prefill_quantum = 2048;
  int max_num_seqs = 1;
  int max_num_batched_tokens = 2048;
  int spec_k = 0;  // 投机解码草稿宽度；0 关闭
  double max_seconds = 0.0;
  bool enable_thinking = false;
  int default_max_tokens = 1024;
  bool verbose = false;

  // 多模态图像开关与限额（对齐 Python serving 默认值）。
  bool vision = true;
  bool vision_int8 = false;
  int max_images = 4;
  int max_image_bytes = 8 * 1024 * 1024;
  int max_image_total_bytes = 16 * 1024 * 1024;
  int max_decode_pixels = 16 * 1024 * 1024;
  int image_min_pixels = 65536;
  int image_max_pixels = 1048576;

  // 并行拓扑（TP / EP / PP）；默认单卡。缺省路径会再读环境变量。
  ParallelConfig parallel;

  EngineConfig to_engine_config() const;
};

// Loads the model, builds the engine and serves HTTP until SIGINT / process end.
// Returns a process exit code.
int run_server(const ServerConfig& cfg);

// Minimal C++ line/JSON server loop used by tests: handles one request then
// returns (mostly for embedding); normal use is run_server().
std::string http_route_for_test(const std::string& method, const std::string& path,
                                const std::string& body, LLMEngine* engine,
                                const ServerConfig& cfg, int* status_out = nullptr);

}  // namespace coffin