// Coffin.cpp -- MOSS-Image FlowMatch Euler scheduler (V2 nearest-grid).
//
// Port of models/mossimage/sample.py. The sigma sequence and the Euler step are
// computed on host fp32 (O(100) scalars); no device round-trip is involved.
//
// Math:
//   * grid(shift): v linspace 1 -> shift/(total+shift-1), then
//     shift*v / (1 + (shift-1)*v).
//   * inference sigmas are snapped to the training grid (nearest, left-boundary
//     tie break, matching torch.searchsorted(side='left')).
//   * step: x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v
//     (multistep2: linear extrapolation of v over the last two steps).
#pragma once

#include <string>
#include <vector>

namespace coffin {

class MossImageScheduler {
 public:
  // num_train_timesteps: training steps (1000); shift: inference grid shift
  // (MOSS uses 5.0); training_shift: training grid shift (1.0); solver:
  // "euler" or "multistep2".
  MossImageScheduler(int num_train_timesteps = 1000, double shift = 5.0,
                     double training_shift = 1.0, const std::string& solver = "euler");

  // Build the sigma grid and snap inference sigmas to training values.
  // Returns the [steps] fp32 timesteps (= sigmas[:-1] * total).
  const std::vector<float>& set_timesteps(int num_inference_steps);

  const std::vector<float>& sigmas() const { return sigmas_; }
  const std::vector<float>& timesteps() const { return timesteps_; }
  int num_train_timesteps() const { return total_; }

  // One integration step. v_prev may be null (Euler fallback on the first step).
  // Returns the new latent (same shape as x).
  std::vector<float> step(const std::vector<float>& v, int index, const std::vector<float>& x,
                          const std::vector<float>* v_prev = nullptr) const;

 private:
  std::vector<double> grid(int count, double shift) const;

  int total_;
  double shift_;
  double training_shift_;
  std::string solver_;
  std::vector<float> sigmas_;
  std::vector<float> timesteps_;
};

}  // namespace coffin
