// Coffin.cpp -- shared model-facing value types (forward requests, linear states).
#pragma once

#include <map>
#include <memory>
#include <vector>

namespace coffin {

struct MMInput;

// One model forward call for one sequence row.
struct ForwardRequest {
  std::vector<int> tokens;            // new tokens to process (non-empty)
  int start_pos = 0;                  // absolute position of tokens[0]
  int row = 0;                        // sequence state row inside the model
  const int32_t* slot_row = nullptr;  // pool slot row for this sequence (length >= start_pos + tokens.size())

  // 该序列的多模态载荷；纯文本请求为 nullptr。模型在前向时按绝对 prompt 位置
  // 切片注入图像嵌入、用三维 mRoPE 位置旋转。分块预填充只传本块对应的切片。
  std::shared_ptr<const MMInput> mm;
  // 解码位置偏移：旋转读 ``pos + rope_delta``，KV 槽位仍停在 ``pos``。纯文本为 0。
  int rope_delta = 0;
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