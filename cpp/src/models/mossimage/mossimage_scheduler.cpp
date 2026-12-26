// MOSS-Image FlowMatch Euler scheduler (V2 nearest-grid), fp32 host port.
// Port of models/mossimage/sample.py; see mossimage_scheduler.hpp for the math.
#include "coffin/models/mossimage/mossimage_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace coffin {

MossImageScheduler::MossImageScheduler(int num_train_timesteps, double shift,
                                       double training_shift, const std::string& solver)
    : total_(num_train_timesteps), shift_(shift), training_shift_(training_shift),
      solver_(solver) {
  if (solver_ != "euler" && solver_ != "multistep2")
    throw std::runtime_error("MossImageScheduler: unknown solver '" + solver_ + "'");
}

std::vector<double> MossImageScheduler::grid(int count, double shift) const {
  const double lower = shift / (static_cast<double>(total_) + shift - 1.0);
  std::vector<double> v(count);
  if (count == 1) {
    v[0] = 1.0;
  } else {
    for (int i = 0; i < count; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(count - 1);
      v[i] = 1.0 + (lower - 1.0) * t;
    }
  }
  std::vector<double> out(count);
  for (int i = 0; i < count; ++i) {
    out[i] = shift * v[i] / (1.0 + (shift - 1.0) * v[i]);
  }
  return out;
}

const std::vector<float>& MossImageScheduler::set_timesteps(int num_inference_steps) {
  std::vector<double> sigmas = grid(num_inference_steps, shift_);
  std::vector<double> training = grid(total_, training_shift_);
  std::reverse(training.begin(), training.end());  // ascending, like Python [::-1]

  const int n = static_cast<int>(sigmas.size());
  std::vector<int> nearest(n);
  for (int i = 0; i < n; ++i) {
    // searchsorted(side='left'): first index with training[j] >= sigma.
    auto it = std::lower_bound(training.begin(), training.end(), sigmas[i]);
    int upper = static_cast<int>(it - training.begin());
    upper = std::clamp(upper, 0, total_ - 1);
    int lower = std::max(upper - 1, 0);
    const double dl = std::fabs(sigmas[i] - training[lower]);
    const double du = std::fabs(training[upper] - sigmas[i]);
    nearest[i] = (dl <= du) ? lower : upper;
  }

  std::vector<double> picked(n);
  for (int i = 0; i < n; ++i) picked[i] = training[nearest[i]];

  std::vector<char> keep(n, 1);
  for (int i = 1; i < n; ++i) keep[i] = (picked[i] != picked[i - 1]);

  sigmas_.clear();
  for (int i = 0; i < n; ++i) {
    if (keep[i]) sigmas_.push_back(static_cast<float>(picked[i]));
  }
  sigmas_.push_back(0.0f);

  timesteps_.resize(sigmas_.size() - 1);
  for (size_t i = 0; i + 1 < sigmas_.size(); ++i) {
    timesteps_[i] = static_cast<float>(static_cast<double>(sigmas_[i]) * total_);
  }
  return timesteps_;
}

std::vector<float> MossImageScheduler::step(const std::vector<float>& v, int index,
                                             const std::vector<float>& x,
                                             const std::vector<float>* v_prev) const {
  if (index < 0 || index + 1 >= static_cast<int>(sigmas_.size()))
    throw std::runtime_error("MossImageScheduler::step: index out of range");
  const float h = sigmas_[index + 1] - sigmas_[index];
  std::vector<float> out(x.size());

  if (solver_ == "multistep2" && v_prev != nullptr && index > 0) {
    const float hp = sigmas_[index] - sigmas_[index - 1];
    const float coef = (h * h) / (2.0f * hp);
    for (size_t i = 0; i < x.size(); ++i) {
      out[i] = x[i] + h * v[i] + coef * (v[i] - (*v_prev)[i]);
    }
  } else {
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] + h * v[i];
  }
  return out;
}

}  // namespace coffin
