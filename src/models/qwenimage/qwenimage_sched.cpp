// Scheduler port (see include/coffin/models/qwenimage/scheduler.hpp).

#include "coffin/models/qwenimage/scheduler.hpp"

#include <cmath>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

Scheduler::Scheduler(int num_train_timesteps, float terminal, float base_seq_len,
                     float max_seq_len, float base_shift, float max_shift)
    : total_(num_train_timesteps),
      terminal_(terminal),
      base_seq_len_(base_seq_len),
      max_seq_len_(max_seq_len),
      base_shift_(base_shift),
      max_shift_(max_shift) {}

double Scheduler::calculate_shift(double image_seq_len, double base_seq_len,
                                  double max_seq_len, double base_shift, double max_shift) {
  double m = (max_shift - base_shift) / (max_seq_len - base_seq_len);
  double b = base_shift - m * base_seq_len;
  return image_seq_len * m + b;
}

const std::vector<float>& Scheduler::set_timesteps(int steps, int image_seq_len) {
  if (steps <= 0) throw std::runtime_error("Scheduler::set_timesteps: steps must be > 0");

  // raw = linspace(1.0, 1/steps, steps) in fp64 (Python builds it in float64).
  std::vector<double> raw(steps);
  if (steps == 1) {
    raw[0] = 1.0;
  } else {
    for (int i = 0; i < steps; ++i) {
      raw[i] = 1.0 - (1.0 - 1.0 / steps) * static_cast<double>(i) / (steps - 1);
    }
  }
  double mu = calculate_shift(image_seq_len, base_seq_len_, max_seq_len_, base_shift_,
                              max_shift_);
  double emu = std::exp(mu);
  std::vector<double> shifted(steps);
  for (int i = 0; i < steps; ++i) {
    shifted[i] = emu / (emu + (1.0 / raw[i] - 1.0));
  }

  // Terminal stretch: scale = (1 - z[-1]) / (1 - terminal); z' = 1 - (1 - z)/scale.
  double one_minus_last = 1.0 - shifted[steps - 1];
  double scale = one_minus_last / (1.0 - terminal_);
  timesteps_.resize(steps);
  sigmas_.resize(steps + 1);
  for (int i = 0; i < steps; ++i) {
    double z = 1.0 - (1.0 - shifted[i]) / scale;
    float zf = static_cast<float>(z);
    sigmas_[i] = zf;
    timesteps_[i] = zf * static_cast<float>(total_);
  }
  sigmas_[steps] = 0.0f;
  return timesteps_;
}

std::vector<float> Scheduler::step(const std::vector<float>& v, int index,
                                  const std::vector<float>& x) const {
  if (v.size() != x.size()) throw std::runtime_error("Scheduler::step: shape mismatch");
  float ds = sigmas_[index + 1] - sigmas_[index];
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] + ds * v[i];
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
