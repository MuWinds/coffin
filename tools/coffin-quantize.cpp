// Coffin.cpp -- offline checkpoint pre-quantisation tool.
//
// Reads a raw safetensors checkpoint directory and writes a pre-quantised
// directory (quant_index.json + quant-000NN-of-000MM.safetensors shards).
// Mirrors coffin/tools/quant_disk.py.

#include "coffin/weights.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Args {
  std::string input;
  std::string output;
  bool include_vision = false;
  int shard_bytes = 2 * 1024 * 1024 * 1000;
};

void print_usage() {
  std::cerr << "usage: coffin-quantize --input <src> --output <dst> "
               "[--include-vision] [--shard-bytes N]\n"
               "\n"
               "Pre-quantise a safetensors checkpoint into coffin's int8-nk format.\n"
               "  --input <src>        raw checkpoint directory (config.json + *.safetensors)\n"
               "  --output <dst>       output directory (quant_index.json + quant-*.safetensors)\n"
               "  --include-vision     also quantise vision tower projections\n"
               "  --shard-bytes N      output shard size budget in bytes (default 2000000000)\n"
               "  -h, --help           show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--input" || a == "--checkpoint") {
      if (++i >= argc) { print_usage(); return 2; }
      args.input = argv[i];
    } else if (a == "--output" || a == "--out") {
      if (++i >= argc) { print_usage(); return 2; }
      args.output = argv[i];
    } else if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else if (a == "--include-vision") {
      args.include_vision = true;
    } else if (a == "--shard-bytes") {
      if (++i >= argc) { print_usage(); return 2; }
      args.shard_bytes = std::stoi(argv[i]);
    } else {
      std::cerr << "unknown argument: " << a << "\n";
      print_usage();
      return 2;
    }
  }

  if (args.input.empty() || args.output.empty()) {
    print_usage();
    return 2;
  }

  try {
    const int n_quant =
        coffin::quantize_checkpoint_dir(args.input, args.output, args.include_vision,
                                        args.shard_bytes);
    std::cout << "source : " << args.input << "\n";
    std::cout << "out    : " << args.output << "\n";
    std::cout << "wrote " << n_quant << " quantised tensors\n";
  } catch (const std::exception& e) {
    std::cerr << "coffin-quantize: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
