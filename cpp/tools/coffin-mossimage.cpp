// coffin-mossimage -- MOSS-Image text-to-image CLI (C++17, zero third-party deps).
//
// Usage:
//   coffin-mossimage -m <model_dir> --prompt "a photo of a cat"
//       [--negative ""] [--height 512] [--width 512] [--steps 20]
//       [--guidance 3.0] [--seed 7] [--skip-layer 22] [--out out.png]
//
// Output format is inferred from the --out extension: .png (minimal zlib stored)
// or .ppm (P6). The model dir holds text_encoder/ transformer/ vae/ tokenizer/.

#include "coffin/models/mossimage/mossimage.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "coffin/json.hpp"

namespace {

struct Args {
  std::string model;
  std::string prompt;
  std::string negative;
  int height = 512;
  int width = 512;
  int steps = 20;
  float guidance = 3.0f;
  int skip_layer = 22;
  std::string solver = "euler";
  uint64_t seed = 7;
  std::string backend = "auto";
  bool keep_all = true;
  bool cfg_reuse = true;
  bool no_vae = false;
  bool fake_text = false;
  bool verbose = false;
  int device = 0;
  std::string out = "out.png";
  std::string serve_dir;
};

void print_usage() {
  std::cerr << "coffin-mossimage -m <model_dir> --prompt <text> [options]\n"
            << "  --negative <text>   negative prompt (default: \"\")\n"
            << "  --height <n>        image height, multiple of 16 (default 512)\n"
            << "  --width <n>         image width, multiple of 16 (default 512)\n"
            << "  --steps <n>         FlowMatch Euler steps (default 20)\n"
            << "  --guidance <f>     CFG strength (default 3.0; <=1 disables)\n"
            << "  --skip-layer <n>    uncond branch skipped layer (default 22; -1 off)\n"
            << "  --solver <name>     ODE solver: euler | multistep2 (default euler)\n"
            << "  --backend <name>    backend: auto | cpu | corex (default auto)\n"
            << "  --keep <mode>       CoreX residency: all | swap (default all)\n"
            << "  --cfg-reuse         enable late-step CFG delta reuse (default on)\n"
            << "  --no-cfg-cache      disable late-step CFG delta reuse (every step full CFG)\n"
            << "  --seed <n>          initial noise seed (default 7)\n"
            << "  --device <n>        device index (CPU backend records and ignores)\n"
            << "  --no-vae            sample only, skip VAE decode\n"
            << "  --fake-text         skip text tower, deterministic random condition from seed\n"
            << "  --verbose           print per-step/layer timing\n"
            << "  --out <path>       output .png or .ppm (default out.png)\n";
}

// 常驻目录队列模式：监听共享目录 queue/ 下的 JSON 请求，复用同一进程内的
// MossImagePipeline（权重常驻显存），把图片与状态写回 out/，供本地 UI 经 SCOW
// REST 文件接口拉取。无需端口转发或内网穿透。
int serve_directory(const Args& base) {
  namespace fs = std::filesystem;
  fs::path root(base.serve_dir);
  fs::path qdir = root / "queue";
  fs::path odir = root / "out";
  fs::path ddir = root / "done";
  std::error_code ec;
  fs::create_directories(qdir, ec);
  fs::create_directories(odir, ec);
  fs::create_directories(ddir, ec);
  if (!fs::is_directory(qdir) || !fs::is_directory(odir)) {
    std::cerr << "[mossimage] serve-dir cannot create queue/out under " << base.serve_dir << "\n";
    return 1;
  }
  auto write_heartbeat = [&]() {
    auto now = std::chrono::system_clock::now();
    auto sec = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    std::ofstream hb(root / "worker.heartbeat", std::ios::trunc);
    hb << sec << "\n";
  };
  coffin::MossImagePipeline pipe(base.model);
  std::cout << "[mossimage] serve-dir ready: " << base.serve_dir << "\n";
  for (;;) {
    write_heartbeat();
    if (fs::exists(root / "shutdown")) break;
    std::vector<fs::path> reqs;
    for (const auto& entry : fs::directory_iterator(qdir, ec)) {
      if (!entry.is_regular_file()) continue;
      const std::string name = entry.path().filename().string();
      if (name.size() < 5 || name.substr(name.size() - 5) != ".json") continue;
      if (name[0] == '.') continue;
      reqs.push_back(entry.path());
    }
    std::sort(reqs.begin(), reqs.end());
    for (const fs::path& req_path : reqs) {
      const std::string stem = req_path.stem().string();
      const fs::path status_path = odir / (stem + ".json");
      const fs::path out_png = odir / (stem + ".png");
      coffin::Json status = coffin::Json::object();
      status["state"] = "running";
      status.write_file(status_path.string(), 2);
      try {
        coffin::Json req;
        bool parsed = false;
        for (int attempt = 0; attempt < 3 && !parsed; ++attempt) {
          try {
            req = coffin::Json::parse_file(req_path.string());
            parsed = true;
          } catch (...) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
          }
        }
        if (!parsed) throw std::runtime_error("invalid request JSON");
        Args a = base;
        a.prompt = req.get_string("prompt", base.prompt);
        if (a.prompt.empty()) throw std::runtime_error("missing prompt");
        a.negative = req.get_string("negative", base.negative);
        a.height = req.get_int("height", base.height);
        a.width = req.get_int("width", base.width);
        a.steps = req.get_int("steps", base.steps);
        a.guidance = static_cast<float>(req.get_number("guidance", base.guidance));
        a.skip_layer = req.get_int("skip_layer", base.skip_layer);
        a.solver = req.get_string("solver", base.solver);
        a.seed = static_cast<uint64_t>(req.get_int64("seed", static_cast<int64_t>(base.seed)));
        a.backend = req.get_string("backend", base.backend);
        a.cfg_reuse = req.get_bool("cfg_reuse", base.cfg_reuse);
        a.no_vae = req.get_bool("no_vae", base.no_vae);
        a.fake_text = req.get_bool("fake_text", base.fake_text);
        a.verbose = req.get_bool("verbose", base.verbose);
        a.device = req.get_int("device", base.device);
        if (a.solver != "euler" && a.solver != "multistep2")
          throw std::runtime_error("unsupported solver: " + a.solver);
        if (a.height < 16 || a.width < 16 || (a.height % 16) != 0 || (a.width % 16) != 0)
          throw std::runtime_error("height/width must be positive multiples of 16");
        coffin::MossImagePipelineOptions opt;
        opt.height = a.height;
        opt.width = a.width;
        opt.steps = a.steps;
        opt.guidance = a.guidance;
        opt.skip_layer = a.skip_layer;
        opt.solver = a.solver;
        opt.seed = a.seed;
        opt.backend = a.backend;
        opt.keep_all = a.keep_all;
        opt.cfg_reuse = a.cfg_reuse;
        opt.skip_vae = a.no_vae;
        opt.fake_text = a.fake_text;
        opt.verbose = a.verbose;
        opt.device = a.device;
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        coffin::Tensor result = pipe.run(a.prompt, a.negative, opt);
        auto t1 = Clock::now();
        status["state"] = "done";
        status["ok"] = true;
        status["total_s"] = std::chrono::duration<double>(t1 - t0).count();
        status["prompt"] = a.prompt;
        if (a.no_vae) {
          // 只采样：返回的是 latent，不落 PNG，状态里记一下形状供调用方核对。
          status["latent_only"] = true;
          status["latent_shape"] = static_cast<int64_t>(result.numel());
        } else {
          coffin::Tensor hwc = coffin::image_to_uint8_hwc(result);
          if (!coffin::write_png(out_png.string(), hwc))
            throw std::runtime_error("write_png failed");
          status["width"] = hwc.shape()[1];
          status["height"] = hwc.shape()[0];
          status["png"] = stem + ".png";
        }
        status.write_file(status_path.string(), 2);
        std::cout << "[mossimage] served " << stem << " in "
                  << status.get_number("total_s", 0.0) << "s\n";
      } catch (const std::exception& e) {
        status["state"] = "done";
        status["ok"] = false;
        status["error"] = e.what();
        status.write_file(status_path.string(), 2);
        std::cerr << "[mossimage] request " << stem << " failed: " << e.what() << "\n";
      }
      fs::rename(req_path, ddir / req_path.filename(), ec);
      if (ec) fs::remove(req_path, ec);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
  }
  pipe.close();
  return 0;
}

bool parse_int(const std::string& s, int& out) {
  try {
    size_t used = 0;
    out = std::stoi(s, &used);
    return used == s.size();
  } catch (...) {
    return false;
  }
}

bool parse_float(const std::string& s, float& out) {
  try {
    size_t used = 0;
    out = static_cast<float>(std::stof(s, &used));
    return used == s.size();
  } catch (...) {
    return false;
  }
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string(name) + " expects a value");
      return argv[++i];
    };
    if (a == "-m" || a == "--model") {
      args.model = next("--model");
    } else if (a == "--prompt") {
      args.prompt = next("--prompt");
    } else if (a == "--negative") {
      args.negative = next("--negative");
    } else if (a == "--height") {
      if (!parse_int(next("--height"), args.height)) return 2;
    } else if (a == "--width") {
      if (!parse_int(next("--width"), args.width)) return 2;
    } else if (a == "--steps") {
      if (!parse_int(next("--steps"), args.steps)) return 2;
    } else if (a == "--guidance") {
      if (!parse_float(next("--guidance"), args.guidance)) return 2;
    } else if (a == "--skip-layer") {
      if (!parse_int(next("--skip-layer"), args.skip_layer)) return 2;
    } else if (a == "--solver") {
      args.solver = next("--solver");
      if (args.solver != "euler" && args.solver != "multistep2") return 2;
    } else if (a == "--backend") {
      args.backend = next("--backend");
      if (args.backend != "auto" && args.backend != "cpu" && args.backend != "corex") return 2;
    } else if (a == "--keep") {
      std::string k = next("--keep");
      if (k == "all") args.keep_all = true;
      else if (k == "swap") args.keep_all = false;
      else return 2;
    } else if (a == "--cfg-reuse") {
      args.cfg_reuse = true;
    } else if (a == "--no-cfg-cache") {
      args.cfg_reuse = false;
    } else if (a == "--no-vae") {
      args.no_vae = true;
    } else if (a == "--fake-text") {
      args.fake_text = true;
    } else if (a == "--verbose") {
      args.verbose = true;
    } else if (a == "--device") {
      if (!parse_int(next("--device"), args.device)) return 2;
    } else if (a == "--seed") {
      try {
        args.seed = std::stoull(next("--seed"));
      } catch (...) {
        return 2;
      }
    } else if (a == "--out") {
      args.out = next("--out");
    } else if (a == "--serve-dir") {
      args.serve_dir = next("--serve-dir");
    } else if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else {
      std::cerr << "unknown argument: " << a << "\n";
      print_usage();
      return 2;
    }
  }

  if (args.model.empty()) {
    std::cerr << "error: --model <model_dir> is required\n";
    print_usage();
    return 2;
  }
  if (!args.serve_dir.empty()) {
    try {
      return serve_directory(args);
    } catch (const std::exception& e) {
      std::cerr << "[mossimage] error: " << e.what() << "\n";
      return 1;
    }
  }
  if (args.prompt.empty()) {
    std::cerr << "error: --prompt is required\n";
    return 2;
  }

  try {
    coffin::MossImagePipelineOptions opt;
    opt.height = args.height;
    opt.width = args.width;
    opt.steps = args.steps;
    opt.guidance = args.guidance;
    opt.skip_layer = args.skip_layer;
    opt.solver = args.solver;
    opt.seed = args.seed;
    opt.backend = args.backend;
    opt.keep_all = args.keep_all;
    opt.cfg_reuse = args.cfg_reuse;
    opt.skip_vae = args.no_vae;
    opt.fake_text = args.fake_text;
    opt.verbose = args.verbose;
    opt.device = args.device;

    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    auto t0 = Clock::now();
    coffin::MossImagePipeline pipe(args.model);
    auto t1 = Clock::now();
    std::cout << "[mossimage] running prompt: " << args.prompt << "\n";
    coffin::Tensor result = pipe.run(args.prompt, args.negative, opt);
    auto t2 = Clock::now();

    if (args.no_vae) {
      // 只采样：返回值是 latent，不落图片。
      std::cout << "[mossimage] no-vae: latent shape ";
      for (size_t d = 0; d < result.shape().size(); ++d) {
        if (d) std::cout << "x";
        std::cout << result.shape()[d];
      }
      std::cout << "\n";
      std::cout << "[timing] model=" << args.model << " load_s=" << secs(t0, t1)
                << " generate_s=" << secs(t1, t2) << " total_s=" << secs(t0, t2) << "\n";
      pipe.close();
      return 0;
    }

    coffin::Tensor hwc = coffin::image_to_uint8_hwc(result);
    const bool png = args.out.size() > 4 && args.out.substr(args.out.size() - 4) == ".png";
    bool ok = png ? coffin::write_png(args.out, hwc) : coffin::write_ppm(args.out, hwc);
    if (!ok) throw std::runtime_error("failed to write " + args.out);
    auto t3 = Clock::now();
    std::cout << "[mossimage] saved " << args.out << " (" << hwc.shape()[1] << "x"
              << hwc.shape()[0] << ")\n";
    std::cout << "[timing] model=" << args.model << " load_s=" << secs(t0, t1)
              << " generate_s=" << secs(t1, t2) << " save_s=" << secs(t2, t3)
              << " total_s=" << secs(t0, t3) << "\n";
    pipe.close();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[mossimage] error: " << e.what() << "\n";
    return 1;
  }
}
