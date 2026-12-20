// coffin-mossimage -- MOSS-Image text-to-image CLI (C++17, zero third-party deps).
//
// Usage:
//   coffin-mossimage -m <model_dir> --prompt "a photo of a cat"
//       [--negative ""] [--height 512] [--width 512] [--steps 20]
//       [--guidance 3.0] [--seed 7] [--skip-layer 22] [--out out.png]
//
// Output format is inferred from the --out extension: .png (minimal zlib stored)
// or .ppm (P6). The model dir holds text_encoder/ transformer/ vae/ tokenizer/.

#include "coffin/mossimage.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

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
  std::string out = "out.png";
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
            << "  --seed <n>          initial noise seed (default 7)\n"
            << "  --out <path>       output .png or .ppm (default out.png)\n";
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
    } else if (a == "--seed") {
      try {
        args.seed = std::stoull(next("--seed"));
      } catch (...) {
        return 2;
      }
    } else if (a == "--out") {
      args.out = next("--out");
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

    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    auto t0 = Clock::now();
    coffin::MossImagePipeline pipe(args.model);
    auto t1 = Clock::now();
    std::cout << "[mossimage] running prompt: " << args.prompt << "\n";
    coffin::Tensor img = pipe.run(args.prompt, args.negative, opt);
    auto t2 = Clock::now();

    coffin::Tensor hwc = coffin::image_to_uint8_hwc(img);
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
