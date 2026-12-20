// Qwen-Image-2.1 FlowMatch Euler scheduler (dynamic shifting + terminal stretch).
//
// Ported from coffin/models/qwenimage/sched.py. Mirrors diffusers
// FlowMatchEulerDiscreteScheduler with use_dynamic_shifting=True,
// time_shift_type="exponential", shift_terminal=0.02.
#pragma once

#include <vector>

namespace coffin {
namespace qwenimage {

class Scheduler {
 public:
  Scheduler(int num_train_timesteps = 1000, float terminal = 0.02f,
            float base_seq_len = 256.0f, float max_seq_len = 4096.0f,
            float base_shift = 0.5f, float max_shift = 1.15f);

  // Official ``calculate_shift``: linear interpolation of ``mu`` by sequence length.
  static double calculate_shift(double image_seq_len, double base_seq_len,
                                double max_seq_len, double base_shift, double max_shift);

  // Lay out the sigma grid for `steps` sampling steps over `image_seq_len` latent
  // tokens. Returns the `[steps]` fp32 timesteps; sigmas has length `steps + 1`.
  const std::vector<float>& set_timesteps(int steps, int image_seq_len);

  // Euler step: x + (sigma_{i+1} - sigma_i) * v, fp32.
  std::vector<float> step(const std::vector<float>& v, int index,
                          const std::vector<float>& x) const;

  const std::vector<float>& timesteps() const { return timesteps_; }
  const std::vector<float>& sigmas() const { return sigmas_; }
  int num_train_timesteps() const { return total_; }

 private:
  int total_;
  float terminal_;
  float base_seq_len_, max_seq_len_, base_shift_, max_shift_;
  std::vector<float> timesteps_;
  std::vector<float> sigmas_;
};

}  // namespace qwenimage
}  // namespace coffin
