// Coffin.cpp -- llama.cpp-style command line inference client.
//
// Loads a checkpoint, encodes the prompt and generates a completion in-process.
// Mirrors entrypoints/cli/runtime.py (generate / chat / info / stream modes).

#include "coffin/engine.hpp"
#include "coffin/image_io.hpp"
#include "coffin/mm_prep.hpp"
#include "coffin/model.hpp"
#include "coffin/protocol.hpp"
#include "coffin/models/qwen35/qwen35.hpp"
#include "coffin/models/qwen4exp/qwen4exp.hpp"
#include "coffin/server.hpp"
#include "coffin/tokenizer.hpp"
#include "coffin/backend_registry.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CliArgs {
  std::string model;
  std::string architecture;
  std::string backend;
  std::string prompt;
  std::string system;
  int n_predict = 64;
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;
  double presence_penalty = 0.0;
  int max_seq = 4096;
  bool quant = true;
  bool prefix_cache = true;
  int num_blocks = -1;
  int block_size = 64;
  int max_num_seqs = 1;
  int spec_k = 0;
  bool chat = false;
  bool info = false;
  bool stream = false;
  long long seed = 0;
  bool has_seed = false;
  bool help = false;
  std::vector<std::string> images;  // --image 可重复：本地文件路径或 data URL
  bool vision = true;               // --no-vision 关闭视觉塔，带图请求直接报错
  bool vision_int8 = false;         // --vision-int8：视觉塔 2D 权重保留 int8
  // 并行拓扑（TP / EP / PP）；缺省全 1 即单卡。
  int tp = 1;
  int ep = 1;
  int pp = 1;
  int rank = 0;
  int world = 1;
};

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " -m <model_dir> [options]\n\n"
      << "Command line inference for coffin.cpp.\n\n"
      << "Required:\n"
      << "  -m, --model <dir>          checkpoint directory\n\n"
      << "Prompt / generation:\n"
      << "  -p, --prompt <text>        prompt text (otherwise read from stdin)\n"
      << "  -n, --n-predict <n>        max completion tokens (default: 64)\n"
      << "      --temp <f>             sampling temperature (default: 0 = greedy)\n"
      << "      --top-p <f>           nucleus sampling threshold (default: 1.0)\n"
      << "      --top-k <n>           top-k sampling (0 = off)\n"
      << "      --presence-penalty <f> presence penalty (default: 0.0)\n"
      << "      --seed <n>            RNG seed for sampling (default 0 = random)\n"
      << "      --image <file|data-url>  attach an image (repeatable; PNG/PPM)\n"
      << "      --no-vision          do not load the vision tower; images are rejected\n"
      << "      --vision-int8        keep the vision tower weights int8\n"
      << "      --system <text>       system message (chat mode)\n"
      << "      --chat                multi-turn chat: read one prompt per stdin line\n"
      << "      --stream              print tokens as they are generated\n"
      << "      --info                print checkpoint metadata and exit\n\n"
      << "Engine / KV cache:\n"
      << "      --max-seq <n>         context window (default: 4096)\n"
      << "      --quant / --no-quant  enable int8 weight quantization (default: on)\n"
      << "      --prefix-cache / --no-prefix-cache\n"
      << "                            enable radix prefix cache (default: on)\n"
      << "      --num-blocks <n>      KV pool blocks (-1 = auto)\n"
      << "      --block-size <n>      tokens per block (default: 64)\n"
      << "      --max-num-seqs <n>    max batched sequences (default: 1)\n"
      << "      --spec-k <n>          speculative decoding draft width (default: 0 = off)\n"
      << "      --backend <name>      compute backend: cpu | hip | corex (default: COFFIN_BACKEND or cpu)\n"
      << "      --arch <name>         override architecture auto-detection\n"
      << "Parallelism (TP / EP / PP; env COFFIN_TP/COFFIN_EP/COFFIN_PP/COFFIN_RANK/COFFIN_WORLD):\n"
      << "      --tp <n>              tensor parallel degree (default: 1)\n"
      << "      --ep <n>              expert parallel degree (default: 1)\n"
      << "      --pp <n>              pipeline parallel degree (default: 1)\n"
      << "      --rank <i>            this rank id in [0, world) (default: 0)\n"
      << "      --world <n>           total rank count (default: 1; must equal tp*ep*pp)\n"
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

bool parse_long_long(const std::string& s, long long& out) {
  try {
    size_t used = 0;
    out = std::stoll(s, &used);
    return used == s.size();
  } catch (const std::exception&) {
    return false;
  }
}

bool parse_double(const std::string& s, double& out) {
  try {
    size_t used = 0;
    out = std::stod(s, &used);
    return used == s.size();
  } catch (const std::exception&) {
    return false;
  }
}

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

int parse_args(int argc, char** argv, CliArgs& a) {
  // 并行拓扑默认值来自环境变量，显式 CLI 参数再覆盖；避免 CLI 的默认全 1
  // 反过来把 COFFIN_TP/COFFIN_EP/COFFIN_PP/COFFIN_RANK/COFFIN_WORLD 冲掉。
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

    auto need_value = [&](const char* name) -> std::string {
      if (value.empty()) {
        if (i + 1 >= argc) { std::cerr << "error: " << name << " requires a value\n"; std::exit(2); }
        value = argv[++i];
      }
      return value;
    };

    if (key == "-h" || key == "--help") {
      a.help = true;
      return 0;
    } else if (key == "-m" || key == "--model") {
      a.model = need_value("--model");
    } else if (key == "--arch") {
      a.architecture = need_value("--arch");
    } else if (key == "--tp") {
      if (!parse_int(need_value("--tp"), a.tp)) { std::cerr << "error: invalid --tp\n"; return 2; }
    } else if (key == "--ep") {
      if (!parse_int(need_value("--ep"), a.ep)) { std::cerr << "error: invalid --ep\n"; return 2; }
    } else if (key == "--pp") {
      if (!parse_int(need_value("--pp"), a.pp)) { std::cerr << "error: invalid --pp\n"; return 2; }
    } else if (key == "--rank") {
      if (!parse_int(need_value("--rank"), a.rank)) { std::cerr << "error: invalid --rank\n"; return 2; }
    } else if (key == "--world") {
      if (!parse_int(need_value("--world"), a.world)) { std::cerr << "error: invalid --world\n"; return 2; }
    } else if (key == "--backend") {
      a.backend = need_value("--backend");
    } else if (key == "--image" || key == "-i") {
      a.images.push_back(need_value("--image"));
    } else if (key == "--no-vision") {
      a.vision = false;
    } else if (key == "--vision-int8") {
      a.vision_int8 = true;
    } else if (key == "-p" || key == "--prompt") {
      a.prompt = need_value("--prompt");
    } else if (key == "--system") {
      a.system = need_value("--system");
    } else if (key == "-n" || key == "--n-predict") {
      if (!parse_int(need_value("--n-predict"), a.n_predict)) {
        std::cerr << "error: invalid --n-predict\n"; return 2;
      }
    } else if (key == "--temp") {
      if (!parse_double(need_value("--temp"), a.temperature)) {
        std::cerr << "error: invalid --temp\n"; return 2;
      }
    } else if (key == "--top-p") {
      if (!parse_double(need_value("--top-p"), a.top_p)) {
        std::cerr << "error: invalid --top-p\n"; return 2;
      }
    } else if (key == "--top-k") {
      if (!parse_int(need_value("--top-k"), a.top_k)) {
        std::cerr << "error: invalid --top-k\n"; return 2;
      }
    } else if (key == "--presence-penalty") {
      if (!parse_double(need_value("--presence-penalty"), a.presence_penalty)) {
        std::cerr << "error: invalid --presence-penalty\n"; return 2;
      }
    } else if (key == "--max-seq") {
      if (!parse_int(need_value("--max-seq"), a.max_seq)) {
        std::cerr << "error: invalid --max-seq\n"; return 2;
      }
    } else if (key == "--quant") {
      a.quant = true;
    } else if (key == "--no-quant") {
      a.quant = false;
    } else if (key == "--prefix-cache") {
      a.prefix_cache = true;
    } else if (key == "--no-prefix-cache") {
      a.prefix_cache = false;
    } else if (key == "--num-blocks") {
      if (!parse_int(need_value("--num-blocks"), a.num_blocks)) {
        std::cerr << "error: invalid --num-blocks\n"; return 2;
      }
    } else if (key == "--block-size") {
      if (!parse_int(need_value("--block-size"), a.block_size)) {
        std::cerr << "error: invalid --block-size\n"; return 2;
      }
    } else if (key == "--max-num-seqs") {
      if (!parse_int(need_value("--max-num-seqs"), a.max_num_seqs)) {
        std::cerr << "error: invalid --max-num-seqs\n"; return 2;
      }
    } else if (key == "--spec-k") {
      if (!parse_int(need_value("--spec-k"), a.spec_k)) {
        std::cerr << "error: invalid --spec-k\n"; return 2;
      }
    } else if (key == "--chat") {
      a.chat = true;
    } else if (key == "--info") {
      a.info = true;
    } else if (key == "--stream") {
      a.stream = true;
    } else if (key == "--seed") {
      if (!parse_long_long(need_value("--seed"), a.seed)) {
        std::cerr << "error: invalid --seed\n"; return 2;
      }
      a.has_seed = true;
    } else {
      std::cerr << "error: unknown argument: " << arg << "\n";
      return 2;
    }
  }
  return 0;
}

void print_info(const coffin::ModelInfo& info) {
  std::cout << "model:        " << info.model_path << "\n";
  std::cout << "architecture: " << info.architecture << "\n";
  std::cout << "family:       " << info.family << "\n";
  std::cout << "vocab:        " << info.vocab_size << "\n";
  std::cout << "max_seq:      " << info.max_seq << "\n";
  std::cout << "layers:       " << info.num_layers << "\n";
  std::cout << "quantized:    " << (info.quantized ? "yes" : "no") << "\n";
  std::cout << "mtp:          " << (info.has_mtp ? "yes" : "no") << "\n";
}

coffin::SamplingParams make_sampling(const coffin::Tokenizer& tok, const CliArgs& a) {
  coffin::SamplingParams sp;
  sp.temperature = a.temperature;
  sp.max_tokens = a.n_predict;
  sp.top_p = a.top_p;
  sp.top_k = a.top_k;
  sp.presence_penalty = a.presence_penalty;
  sp.eos = std::set<int>(tok.eos_ids().begin(), tok.eos_ids().end());
  sp.ignore_eos = false;
  sp.seed = (a.has_seed && a.seed > 0) ? static_cast<uint64_t>(a.seed) : 0;
  return sp;
}

std::string mime_for_path(const std::string& path) {
  std::string ext = std::filesystem::path(path).extension().string();
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".ppm") return "image/x-portable-pixmap";
  return "image/png";
}

// 把 --image 参数（本地路径或 data URL）统一成 base64 + mime 片段。
std::vector<coffin::ImagePart> load_image_args(const std::vector<std::string>& args) {
  std::vector<coffin::ImagePart> out;
  for (const std::string& arg : args) {
    if (arg.rfind("data:", 0) == 0) {
      coffin::DataUrlMeta meta = coffin::parse_data_url(arg, 8 * 1024 * 1024);
      out.push_back({meta.b64, meta.mime});
      continue;
    }
    std::ifstream f(arg, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open image: " + arg);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)),
                                     std::istreambuf_iterator<char>());
    coffin::ImagePart img;
    img.b64 = coffin::base64_encode(bytes);
    img.mime = mime_for_path(arg);
    out.push_back(std::move(img));
  }
  return out;
}

// 为当前 prompt 准备多模态输入；无图时返回空 mm、原样 ids。
coffin::PreparedMM prepare_cli_mm(const std::vector<coffin::ImagePart>& images,
                                   coffin::LLMEngine& engine, const coffin::Tokenizer& tok,
                                   std::vector<int> ids, bool vision_enabled,
                                   bool vision_int8) {
  coffin::PreparedMM prepared;
  prepared.prompt_ids = std::move(ids);
  if (images.empty()) return prepared;

  if (!vision_enabled) {
    throw std::runtime_error("this server was started with --no-vision: image inputs are disabled");
  }
  coffin::Qwen35* q = dynamic_cast<coffin::Qwen35*>(&engine.model_ref());
  coffin::Qwen4Exp* q4 = dynamic_cast<coffin::Qwen4Exp*>(&engine.model_ref());
  coffin::ServerLimits limits;
  if (q && q->has_vision()) {
    return coffin::prepare_request_mm(images, *q, tok, prepared.prompt_ids, limits,
                                      vision_int8);
  }
  if (q4 && q4->has_vision()) {
    return coffin::prepare_request_mm(images, *q4, tok, prepared.prompt_ids, limits,
                                      vision_int8);
  }
  throw std::runtime_error(
      "this server cannot serve images (no vision tower was loaded; see --no-vision)");
}

}  // namespace

int main(int argc, char** argv) {
  CliArgs args;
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

  // Tokenizer up front: a missing/broken tokenizer is a load failure the user
  // should see before anything touches the checkpoint.
  coffin::Tokenizer tok;
  try {
    tok = coffin::Tokenizer::load(args.model);
  } catch (const std::exception& e) {
    std::cerr << "error: failed to load tokenizer from " << args.model << ": " << e.what() << "\n";
    return 1;
  }

  if (args.info) {
    try {
      coffin::ModelInfo info = coffin::describe_model(args.model, args.architecture);
      print_info(info);
      std::cout << "backend:       " << backend << " (available: "
                << join(coffin::available_backends(), ", ") << ")\n";
    } catch (const std::exception& e) {
      std::cerr << "error: failed to describe model: " << e.what() << "\n";
      return 1;
    }
    // --info alone prints metadata and exits; prompt generation still runs when
    // the caller also supplied a prompt or chat mode.
    if (!args.chat && args.prompt.empty()) return 0;
  }

  coffin::ServerConfig sc;
  sc.model_dir = args.model;
  sc.architecture = args.architecture;
  sc.backend = backend;
  sc.max_seq = args.max_seq;
  sc.quant = args.quant;
  sc.prefix_cache = args.prefix_cache;
  sc.num_blocks = args.num_blocks;
  sc.block_size = args.block_size;
  sc.max_num_seqs = args.max_num_seqs;
  sc.spec_k = args.spec_k;

  // 并行拓扑：先读环境变量，CLI 显式参数覆盖；校验组合合法性。
  coffin::ParallelConfig pc = coffin::parallel_config_from_env();
  pc.tp = args.tp;
  pc.ep = args.ep;
  pc.pp = args.pp;
  pc.rank = args.rank;
  pc.world = args.world;
  try {
    pc.validate();
  } catch (const std::exception& e) {
    std::cerr << "error: invalid parallel configuration: " << e.what() << "\n";
    return 1;
  }

  std::unique_ptr<coffin::Model> model;
  const auto load_t0 = std::chrono::steady_clock::now();
  try {
    model = coffin::create_model(args.model, args.max_seq, args.quant, 1, args.architecture, pc);
  } catch (const std::exception& e) {
    std::cerr << "error: failed to load model: " << e.what() << "\n";
    return 1;
  }

  coffin::LLMEngine engine(sc.to_engine_config(), std::move(model));
  engine.build();
  const auto load_t1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(load_t1 - load_t0).count();
  std::cerr << "[timing] load_s=" << load_s << "\n";

  const coffin::SamplingParams sp = make_sampling(tok, args);

  std::vector<coffin::ImagePart> images;
  try {
    images = load_image_args(args.images);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  const std::string kImageMarker = "<|vision_start|><|image_pad|><|vision_end|>";

  if (args.chat) {
    std::vector<coffin::ChatMessage> msgs;
    if (!args.system.empty()) {
      coffin::ChatMessage sys;
      sys.role = "system";
      sys.content = args.system;
      msgs.push_back(sys);
    }
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      coffin::ChatMessage user;
      user.role = "user";
      user.content = images.empty() ? line : kImageMarker + line;
      msgs.push_back(user);

      const std::string prompt = tok.apply_chat_template(msgs, true, sc.enable_thinking, {});
      std::vector<int> ids = tok.encode(prompt, false);

      coffin::PreparedMM prepared;
      try {
        prepared = prepare_cli_mm(images, engine, tok, ids, args.vision, args.vision_int8);
      } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
      }
      ids = prepared.prompt_ids;

      std::string stop_reason;
      auto t0 = std::chrono::steady_clock::now();
      std::vector<int> gen = engine.generate(ids, sp, prepared.mm, &stop_reason);
      auto t1 = std::chrono::steady_clock::now();

      const std::string text = tok.decode(gen, true);
      std::cout << text << "\n";

      double secs = std::chrono::duration<double>(t1 - t0).count();
      double tok_s = secs > 0.0 ? static_cast<double>(gen.size()) / secs : 0.0;
      std::cout << "[" << ids.size() << " prompt tok, " << gen.size() << " new, "
                << tok_s << " tok/s]\n";

      coffin::ChatMessage assistant;
      assistant.role = "assistant";
      assistant.content = text;
      msgs.push_back(assistant);
    }
    return 0;
  }

  // One-shot prompt: --prompt, otherwise read the first non-empty stdin line.
  std::string prompt = args.prompt;
  if (prompt.empty()) {
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty()) { prompt = line; break; }
    }
  }
  if (prompt.empty()) {
    std::cerr << "error: empty prompt (use -p/--prompt or pipe text into stdin)\n";
    return 1;
  }

  std::string mm_prompt = prompt;
  if (!images.empty()) mm_prompt = kImageMarker + prompt;
  std::vector<int> ids = tok.encode(mm_prompt, false);
  coffin::PreparedMM prepared;
  try {
    prepared = prepare_cli_mm(images, engine, tok, ids, args.vision, args.vision_int8);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  ids = prepared.prompt_ids;

  if (args.stream) {
    coffin::Sequence* seq = engine.add_request(ids, sp, prepared.mm);
    size_t generated = 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point t_first{};
    while (!seq->finished()) {
      std::vector<coffin::EngineEvent> events = engine.step();
      for (const coffin::EngineEvent& ev : events) {
        if (ev.has_token) {
          if (generated == 0) t_first = std::chrono::steady_clock::now();
          std::cout << tok.decode({ev.token}, true);
          std::cout.flush();
          ++generated;
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_s = std::chrono::duration<double>(t1 - t0).count();
    const double ttft_ms = generated > 0
                               ? std::chrono::duration<double, std::milli>(t_first - t0).count()
                               : total_s * 1000.0;
    const double dec_s = generated > 1 ? std::chrono::duration<double>(t1 - t_first).count() : 0.0;
    const double dec_tok_s = (generated > 1 && dec_s > 0.0)
                                 ? static_cast<double>(generated - 1) / dec_s
                                 : 0.0;
    const double tok_s = total_s > 0.0 ? static_cast<double>(generated) / total_s : 0.0;
    std::cout << "\n[" << ids.size() << " prompt tok, " << generated << " new, "
              << "ttft=" << ttft_ms << "ms, decode=" << dec_tok_s << " tok/s, avg="
              << tok_s << " tok/s]\n";
    return 0;
  }

  std::string stop_reason;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int> gen = engine.generate(ids, sp, prepared.mm, &stop_reason);
  auto t1 = std::chrono::steady_clock::now();

  const std::string text = tok.decode(gen, true);
  std::cout << text << "\n";

  double secs = std::chrono::duration<double>(t1 - t0).count();
  double tok_s = secs > 0.0 ? static_cast<double>(gen.size()) / secs : 0.0;
  std::cout << "[" << ids.size() << " prompt tok, " << gen.size() << " new, "
            << tok_s << " tok/s]\n";
  return 0;
}
