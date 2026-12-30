// coffin-qwenimage -- Qwen-Image-2.1 text-to-image CLI (C++17, zero third-party deps).
//
// Usage:
//   coffin-qwenimage -m <model_dir> --prompt "a photo of a cat"
//       [--negative ""] [--size 512x512] [--steps 4] [--seed 7] [--out out.png]
//   coffin-qwenimage -m <model_dir> --image cond.png --prompt "edit" ...
//
// Output format is inferred from the --out extension: .png (minimal zlib stored)
// or .ppm (P6). The model dir holds text_encoder/ transformer/ vae/ scheduler/
// and tokenizer.json.
//
// t2i runs end-to-end (prompt -> tokenizer -> text tower -> DiT sampler -> VAE ->
// PNG/PPM). i2i routes the condition image through the Qwen3-VL vision tower:
// patch features fill the text-encoder image slots, and the VAE-encoded condition
// latent is packed as the DiT joint-sequence prefix.

#include "coffin/models/qwenimage/qwenimage.hpp"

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
  std::string image;
  std::string size = "1024x1024";
  int height = 1024;
  int width = 1024;
  int steps = 4;
  float guidance = 1.0f;
  uint64_t seed = 7;
  std::string out = "out.png";
};

void print_usage() {
  std::cerr << "coffin-qwenimage -m <model_dir> --prompt <text> [options]\n"
            << "  --negative <text>   negative prompt for CFG (default \"\")\n"
            << "  --guidance <f>      CFG strength (default 1.0; <=1 disables)\n"
            << "  --image <path>      condition image for I2I (vision tower features)\n"
            << "  --size <WxH>        image size, multiple of 16 (default 1024x1024)\n"
            << "  --steps <n>         FlowMatch Euler steps (default 4)\n"
            << "  --seed <n>          initial noise seed (default 7)\n"
            << "  --out <path>        output .png or .ppm (default out.png)\n";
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

bool parse_size(const std::string& s, int& h, int& w) {
  auto x = s.find('x');
  if (x == std::string::npos) return false;
  return parse_int(s.substr(0, x), w) && parse_int(s.substr(x + 1), h);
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
    } else if (a == "--image") {
      args.image = next("--image");
    } else if (a == "--size") {
      if (!parse_size(next("--size"), args.height, args.width)) return 2;
    } else if (a == "--steps") {
      if (!parse_int(next("--steps"), args.steps)) return 2;
    } else if (a == "--guidance") {
      if (!parse_float(next("--guidance"), args.guidance)) return 2;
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
  if (args.prompt.empty() && args.image.empty()) {
    std::cerr << "error: --prompt (or --image for I2I) is required\n";
    print_usage();
    return 2;
  }

  try {
    coffin::qwenimage::PipelineParams opt;
    opt.height = args.height;
    opt.width = args.width;
    opt.steps = args.steps;
    opt.guidance = args.guidance;
    opt.negative_prompt = args.negative;
    opt.seed = args.seed;

    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    auto t0 = Clock::now();
    coffin::qwenimage::Pipeline pipe(args.model);
    auto t1 = Clock::now();
    coffin::qwenimage::ImageData img;

    if (!args.image.empty()) {
      img = pipe.i2i(args.prompt, args.image, opt);
    } else {
      std::cout << "[qwenimage] running prompt: " << args.prompt << "\n";
      img = pipe.t2i(args.prompt, opt);
    }
    auto t2 = Clock::now();

    coffin::qwenimage::write_image(args.out, img);
    auto t3 = Clock::now();
    std::cout << "[qwenimage] saved " << args.out << " (" << img.width << "x"
              << img.height << ")\n";
    std::cout << "[timing] model=" << args.model << " load_s=" << secs(t0, t1)
              << " generate_s=" << secs(t1, t2) << " save_s=" << secs(t2, t3)
              << " total_s=" << secs(t0, t3) << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[qwenimage] error: " << e.what() << "\n";
    return 1;
  }
}
