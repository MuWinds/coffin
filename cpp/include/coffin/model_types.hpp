// Coffin.cpp -- shared model-facing value types (forward requests, linear states).
#pragma once

#include <map>
#include <vector>

namespace coffin {

// One model forward call for one sequence row.
struct ForwardRequest {
  std::vector<int> tokens;            // new tokens to process (non-empty)
  int start_pos = 0;                  // absolute position of tokens[0]
  int row = 0;                        // sequence state row inside the model
  const int32_t* slot_row = nullptr;  // pool slot row for this sequence (length >= start_pos + tokens.size())
};

// Recurrent + conv state of one linear-attention layer for one sequence row.
struct LinearLayerState {
  int layer = -1;               // global layer index in the model
  std::vector<float> conv;      // [conv_dim, kernel-1] row-major
  std::vector<float> recurrent; // [num_v, dk, dv] row-major
};

// Full snapshot of all linear-attention layers for one sequence row.
struct LinearStateSnapshot {
  std::map<int, LinearLayerState> layers;  // key: global layer index
  bool empty() const { return layers.empty(); }
  size_t nbytes() const {
    size_t t = 0;
    for (const auto& kv : layers)
      t += (kv.second.conv.size() + kv.second.recurrent.size()) * sizeof(float);
    return t;
  }
};

}  // namespace coffin