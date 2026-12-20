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
  int num_blocks = -1;
  int block_size = 64;
  int max_num_seqs = 1;
  int spec_k = 0;
  int default_max_tokens = 1024;
  bool enable_thinking = false;
  bool verbose = false;
  bool help = false;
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
      << "      --num-blocks <n>      KV pool blocks (-1 = auto)\n"
      << "      --block-size <n>      tokens per block (default: 64)\n"
      << "      --max-num-seqs <n>    max batched sequences (default: 1)\n"
      << "      --spec-k <n>          speculative decoding draft width (default: 0 = off)\n"
      << "      --default-max-tokens <n>\n"
      << "                            default completion tokens (default: 1024)\n"
      << "      --enable-thinking     enable the model reasoning segment\n"
      << "      --verbose             verbose logging\n"
      << "  -h, --help                show this help\n";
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
  cfg.num_blocks = args.num_blocks;
  cfg.block_size = args.block_size;
  cfg.max_num_seqs = args.max_num_seqs;
  cfg.spec_k = args.spec_k;
  cfg.default_max_tokens = args.default_max_tokens;
  cfg.enable_thinking = args.enable_thinking;
  cfg.verbose = args.verbose;

  try {
    return coffin::run_server(cfg);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
