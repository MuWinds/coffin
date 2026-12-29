// Coffin.cpp -- OpenAI-compatible HTTP/SSE server command line entry point.
//
// Loads the checkpoint, builds the embedded engine and serves until SIGINT /
// CTRL-C. Mirrors entrypoints/openai/app.py and entrypoints/cli/runtime.py.

#include "coffin/server.hpp"
#include "coffin/backend_registry.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ServerArgs {
  std::string model;
  std::string architecture;
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string backend;
  int max_seq = 4096;
  bool quant = true;
  bool prefix_cache = true;
  std::string disk_cache_dir;
  double disk_cache_ttl_hours = 72.0;
  double disk_cache_max_gb = 16.0;
  int num_blocks = -1;
  int block_size = 64;
  int snapshots = 8;
  int max_state_snapshots = 32;
  int snapshot_interval = 2048;
  int prefill_quantum = 2048;
  int max_num_seqs = 1;
  int spec_k = 0;
  int default_max_tokens = 1024;
  bool enable_thinking = false;
  bool verbose = false;
  bool vision = true;
  bool vision_int8 = false;
  int max_images = 4;
  int max_image_bytes = 8 * 1024 * 1024;
  int max_image_total_bytes = 16 * 1024 * 1024;
  int max_decode_pixels = 16 * 1024 * 1024;
  int image_min_pixels = 65536;
  int image_max_pixels = 1048576;
  double max_seconds = 0.0;
  bool help = false;
  int tp = 1;
  int ep = 1;
  int pp = 1;
  int rank = 0;
  int world = 1;
};

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " -m <model_dir> [options]\n\n"
      << "OpenAI-compatible HTTP/SSE server for coffin.cpp.\n\n"
      << "Required:\n"
      << "  -m, --model <dir>          checkpoint directory\n\n"
      << "Options:\n"
      << "      --backend <name>      compute backend: cpu | hip | corex (default: COFFIN_BACKEND or cpu)\n"
      << "      --arch <name>         override architecture auto-detection\n"
      << "      --host <addr>         bind address (default: 127.0.0.1)\n"
      << "      --port <n>            listen port (default: 8080)\n"
      << "      --max-seq <n>         context window (default: 4096)\n"
      << "      --quant / --no-quant  enable int8 weight quantization (default: on)\n"
      << "      --prefix-cache / --no-prefix-cache\n"
      << "                            enable radix prefix cache (default: on)\n"
      << "      --disk-cache-dir <dir>\n"
      << "                            persist prefix KV blocks + linear states on disk (cross-restart)\n"
      << "      --disk-cache-ttl-hours <f>\n"
      << "                            disk cache entry TTL in hours (default: 72; <=0 disables expiry)\n"
      << "      --disk-cache-max-gb <f>\n"
      << "                            disk cache footprint cap; oldest entries evicted first (default: 16)\n"
      << "      --num-blocks <n>      KV pool blocks (-1 = auto)\n"
      << "      --block-size <n>      tokens per block (default: 64)\n"
      << "      --snapshots <n>       max linear-state checkpoints kept per path (default: 8)\n"
      << "      --max-state-snapshots <n>\n"
      << "                            global LRU cap of linear-state checkpoints (default: 32)\n"
      << "      --snapshot-interval <n>\n"
      << "                            checkpoint spacing in tokens, rounded to blocks (default: 2048)\n"
      << "      --prefill-quantum <n> max tokens per prefill chunk (default: 2048)\n"
      << "      --max-num-seqs <n>    max batched sequences (default: 1)\n"
      << "      --spec-k <n>          speculative decoding draft width (default: 0 = off)\n"
      << "      --default-max-tokens <n>\n"
      << "                            default completion tokens (default: 1024)\n"
      << "      --enable-thinking     enable the model reasoning segment\n"
      << "      --verbose             verbose logging\n"
      << "      --no-vision           disable image input handling\n"
      << "      --vision-int8         request int8 vision tower weights when available\n"
      << "      --max-images <n>      max images per request (default: 4)\n"
      << "      --max-image-bytes <n> max decoded bytes per image (default: 8 MiB)\n"
      << "      --max-image-total-bytes <n>\n"
      << "                            max total base64 bytes per request (default: 16 MiB)\n"
      << "      --max-decode-pixels <n>\n"
      << "                            max decoded pixels per image (default: 16M)\n"
      << "      --image-min-pixels <n> / --image-max-pixels <n>\n"
      << "                            Qwen3-VL image resize bounds (default: 65536 / 1048576)\n"
      << "      --max-seconds <f>     per-request timeout (0 = none)\n"
      << "Parallelism (TP / EP / PP; env COFFIN_TP/COFFIN_EP/COFFIN_PP/COFFIN_RANK/COFFIN_WORLD):\n"
      << "      --tp <n>              tensor parallel degree (default: 1)\n"
      << "      --ep <n>              expert parallel degree (default: 1)\n"
      << "      --pp <n>              pipeline parallel degree (default: 1)\n"
      << "      --rank <i>            this rank id in [0, world) (default: 0)\n"
      << "      --world <n>           total rank count (default: 1; must equal tp*ep*pp)\n"
      << "  -h, --help                show this help\n";
}

// 取下一个位置参数；缺失时打印错误并退出（与现有分支一致）。
std::string next_arg(int argc, char** argv, int& i, const char* name) {
  if (i + 1 >= argc) {
    std::cerr << "error: " << name << " requires a value\n";
    std::exit(2);
  }
  return argv[++i];
}

bool parse_int(const std::string& s, int& out) {
  try {
    size_t used = 0;
    long v = std::stol(s, &used);
    if (used != s.size()) return false;
    out = static_cast<int>(v);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// Splits "--key=value" into (key, value); returns value empty when absent.
std::string split_flag(const std::string& arg, std::string& key) {
  size_t eq = arg.find('=');
  if (eq == std::string::npos) {
    key = arg;
    return std::string();
  }
  key = arg.substr(0, eq);
  return arg.substr(eq + 1);
}

std::string join(const std::vector<std::string>& parts, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out += sep;
    out += parts[i];
  }
  return out;
}

int parse_args(int argc, char** argv, ServerArgs& a) {
  // 并行拓扑默认值来自环境变量，显式 CLI 参数再覆盖。
  coffin::ParallelConfig envpc = coffin::parallel_config_from_env();
  a.tp = envpc.tp;
  a.ep = envpc.ep;
  a.pp = envpc.pp;
  a.rank = envpc.rank;
  a.world = envpc.world;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    std::string key;
    std::string value = split_flag(arg, key);

    if (key == "-h" || key == "--help") {
      a.help = true;
      return 0;
    } else if (key == "-m" || key == "--model") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --model requires a value\n"; return 2; }
        value = argv[++i];
      }
      a.model = value;
    } else if (key == "--arch") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --arch requires a value\n"; return 2; }
        value = argv[++i];
      }
      a.architecture = value;
    } else if (key == "--backend") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --backend requires a value\n"; return 2; }
        value = argv[++i];
      }
      a.backend = value;
    } else if (key == "--host") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --host requires a value\n"; return 2; }
        value = argv[++i];
      }
      a.host = value;
    } else if (key == "--port") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --port requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.port)) { std::cerr << "error: invalid port: " << value << "\n"; return 2; }
    } else if (key == "--max-seq") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --max-seq requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.max_seq)) { std::cerr << "error: invalid --max-seq\n"; return 2; }
    } else if (key == "--quant") {
      a.quant = true;
    } else if (key == "--no-quant") {
      a.quant = false;
    } else if (key == "--prefix-cache") {
      a.prefix_cache = true;
    } else if (key == "--no-prefix-cache") {
      a.prefix_cache = false;
    } else if (key == "--disk-cache-dir") {
      if (value.empty()) value = next_arg(argc, argv, i, "--disk-cache-dir");
      a.disk_cache_dir = value;
    } else if (key == "--disk-cache-ttl-hours") {
      if (value.empty()) value = next_arg(argc, argv, i, "--disk-cache-ttl-hours");
      try { a.disk_cache_ttl_hours = std::stod(value); } catch (...) { std::cerr << "error: invalid --disk-cache-ttl-hours\n"; return 2; }
    } else if (key == "--disk-cache-max-gb") {
      if (value.empty()) value = next_arg(argc, argv, i, "--disk-cache-max-gb");
      try { a.disk_cache_max_gb = std::stod(value); } catch (...) { std::cerr << "error: invalid --disk-cache-max-gb\n"; return 2; }
    } else if (key == "--num-blocks") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --num-blocks requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.num_blocks)) { std::cerr << "error: invalid --num-blocks\n"; return 2; }
    } else if (key == "--block-size") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --block-size requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.block_size)) { std::cerr << "error: invalid --block-size\n"; return 2; }
    } else if (key == "--snapshots") {
      if (value.empty()) value = next_arg(argc, argv, i, "--snapshots");
      if (!parse_int(value, a.snapshots)) { std::cerr << "error: invalid --snapshots\n"; return 2; }
    } else if (key == "--max-state-snapshots") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-state-snapshots");
      if (!parse_int(value, a.max_state_snapshots)) { std::cerr << "error: invalid --max-state-snapshots\n"; return 2; }
    } else if (key == "--snapshot-interval") {
      if (value.empty()) value = next_arg(argc, argv, i, "--snapshot-interval");
      if (!parse_int(value, a.snapshot_interval)) { std::cerr << "error: invalid --snapshot-interval\n"; return 2; }
    } else if (key == "--prefill-quantum") {
      if (value.empty()) value = next_arg(argc, argv, i, "--prefill-quantum");
      if (!parse_int(value, a.prefill_quantum)) { std::cerr << "error: invalid --prefill-quantum\n"; return 2; }
    } else if (key == "--max-num-seqs") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --max-num-seqs requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.max_num_seqs)) { std::cerr << "error: invalid --max-num-seqs\n"; return 2; }
    } else if (key == "--spec-k") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --spec-k requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.spec_k)) { std::cerr << "error: invalid --spec-k\n"; return 2; }
    } else if (key == "--default-max-tokens") {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: --default-max-tokens requires a value\n"; return 2; }
        value = argv[++i];
      }
      if (!parse_int(value, a.default_max_tokens)) { std::cerr << "error: invalid --default-max-tokens\n"; return 2; }
    } else if (key == "--enable-thinking") {
      a.enable_thinking = true;
    } else if (key == "--verbose") {
      a.verbose = true;
    } else if (key == "--no-vision") {
      a.vision = false;
    } else if (key == "--vision-int8") {
      a.vision_int8 = true;
    } else if (key == "--max-images") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-images");
      if (!parse_int(value, a.max_images)) { std::cerr << "error: invalid --max-images\n"; return 2; }
    } else if (key == "--max-image-bytes") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-image-bytes");
      if (!parse_int(value, a.max_image_bytes)) { std::cerr << "error: invalid --max-image-bytes\n"; return 2; }
    } else if (key == "--max-image-total-bytes") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-image-total-bytes");
      if (!parse_int(value, a.max_image_total_bytes)) { std::cerr << "error: invalid --max-image-total-bytes\n"; return 2; }
    } else if (key == "--max-decode-pixels") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-decode-pixels");
      if (!parse_int(value, a.max_decode_pixels)) { std::cerr << "error: invalid --max-decode-pixels\n"; return 2; }
    } else if (key == "--image-min-pixels") {
      if (value.empty()) value = next_arg(argc, argv, i, "--image-min-pixels");
      if (!parse_int(value, a.image_min_pixels)) { std::cerr << "error: invalid --image-min-pixels\n"; return 2; }
    } else if (key == "--image-max-pixels") {
      if (value.empty()) value = next_arg(argc, argv, i, "--image-max-pixels");
      if (!parse_int(value, a.image_max_pixels)) { std::cerr << "error: invalid --image-max-pixels\n"; return 2; }
    } else if (key == "--max-seconds") {
      if (value.empty()) value = next_arg(argc, argv, i, "--max-seconds");
      try { a.max_seconds = std::stod(value); } catch (...) { std::cerr << "error: invalid --max-seconds\n"; return 2; }
    } else if (key == "--tp") {
      if (value.empty()) value = next_arg(argc, argv, i, "--tp");
      if (!parse_int(value, a.tp)) { std::cerr << "error: invalid --tp\n"; return 2; }
    } else if (key == "--ep") {
      if (value.empty()) value = next_arg(argc, argv, i, "--ep");
      if (!parse_int(value, a.ep)) { std::cerr << "error: invalid --ep\n"; return 2; }
    } else if (key == "--pp") {
      if (value.empty()) value = next_arg(argc, argv, i, "--pp");
      if (!parse_int(value, a.pp)) { std::cerr << "error: invalid --pp\n"; return 2; }
    } else if (key == "--rank") {
      if (value.empty()) value = next_arg(argc, argv, i, "--rank");
      if (!parse_int(value, a.rank)) { std::cerr << "error: invalid --rank\n"; return 2; }
    } else if (key == "--world") {
      if (value.empty()) value = next_arg(argc, argv, i, "--world");
      if (!parse_int(value, a.world)) { std::cerr << "error: invalid --world\n"; return 2; }
    } else {
      std::cerr << "error: unknown argument: " << arg << "\n";
      return 2;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  ServerArgs args;
  int rc = parse_args(argc, argv, args);
  if (rc != 0) return rc;
  if (args.help) {
    print_usage(argv[0]);
    return 0;
  }
  if (args.model.empty()) {
    std::cerr << "error: --model <model_dir> is required (see --help)\n";
    return 1;
  }

  const std::string backend = args.backend.empty() ? coffin::default_backend_name() : args.backend;
  std::string backend_err;
  if (!coffin::select_backend(backend, &backend_err)) {
    std::cerr << "error: backend '" << backend << "' unavailable: " << backend_err << "\n";
    std::cerr << "available backends: " << join(coffin::available_backends(), ", ") << "\n";
    return 1;
  }

  coffin::ServerConfig cfg;
  cfg.model_dir = args.model;
  cfg.architecture = args.architecture;
  cfg.backend = backend;
  cfg.host = args.host;
  cfg.port = args.port;
  cfg.max_seq = args.max_seq;
  cfg.quant = args.quant;
  cfg.prefix_cache = args.prefix_cache;
  cfg.disk_cache_dir = args.disk_cache_dir;
  cfg.disk_cache_ttl_hours = args.disk_cache_ttl_hours;
  cfg.disk_cache_max_gb = args.disk_cache_max_gb;
  cfg.num_blocks = args.num_blocks;
  cfg.block_size = args.block_size;
  cfg.snapshots = args.snapshots;
  cfg.max_state_snapshots = args.max_state_snapshots;
  cfg.snapshot_interval = args.snapshot_interval;
  cfg.prefill_quantum = args.prefill_quantum;
  cfg.max_num_seqs = args.max_num_seqs;
  cfg.spec_k = args.spec_k;
  cfg.default_max_tokens = args.default_max_tokens;
  cfg.enable_thinking = args.enable_thinking;
  cfg.verbose = args.verbose;
  cfg.vision = args.vision;
  cfg.vision_int8 = args.vision_int8;
  cfg.max_images = args.max_images;
  cfg.max_image_bytes = args.max_image_bytes;
  cfg.max_image_total_bytes = args.max_image_total_bytes;
  cfg.max_decode_pixels = args.max_decode_pixels;
  cfg.image_min_pixels = args.image_min_pixels;
  cfg.image_max_pixels = args.image_max_pixels;
  cfg.max_seconds = args.max_seconds;
  cfg.parallel.tp = args.tp;
  cfg.parallel.ep = args.ep;
  cfg.parallel.pp = args.pp;
  cfg.parallel.rank = args.rank;
  cfg.parallel.world = args.world;

  try {
    return coffin::run_server(cfg);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
