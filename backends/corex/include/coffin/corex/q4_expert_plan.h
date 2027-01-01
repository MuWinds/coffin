#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace coffin {
namespace corex {

// Layout of the sorted activations for one MoE layer. Only the assigned rows
// are referenced by the inverse permutation, so padding never enters a sum.
struct Q4ExpertPlan {
  struct Batch {
    int first, count, start, rows;
  };
  std::vector<Batch> batches;
  // [initial cursors][expert IDs in GEMM order][small tiles: expert, offset, rows]
  std::vector<int32_t> data;
  int experts, hot = 0, hot_rows = 0, rows = 0;

  int tiles() const { return (static_cast<int>(data.size()) - experts - hot) / 3; }

  Q4ExpertPlan(const std::vector<int32_t>& counts, int threshold, int limit, bool strided)
      : data(counts.size()), experts(static_cast<int>(counts.size())) {
    for (int e = 0; e < experts; ++e)
      if (counts[e] > 0 && counts[e] >= threshold) data.push_back(e);
    hot = static_cast<int>(data.size()) - experts;
    if (strided) {
      std::stable_sort(data.begin() + experts, data.end(),
                       [&](int a, int b) { return counts[a] < counts[b]; });
    }
    limit = std::max(1, limit);
    for (int i = 0; i < hot;) {
      int n = std::min(limit, hot - i);
      int stride = 0;
      if (strided) {
        // Group similar sizes. Multiples of 64 avoid slow skinny TN shapes.
        const int smallest = counts[data[experts + i]];
        while (n > 1 && counts[data[experts + i + n - 1]] > smallest + std::max(32, smallest / 4))
          --n;
        // Avoid doubling the padding of a nearly full batch just because
        // the last few experts cross a 64-row boundary.
        int same = n;
        const int ceiling = (smallest + 63) / 64 * 64;
        while (same > 1 && counts[data[experts + i + same - 1]] > ceiling) --same;
        if (same >= 4 && same * 2 >= n) n = same;
        if (n > 1) stride = (counts[data[experts + i + n - 1]] + 63) / 64 * 64;
      }
      batches.push_back({i, n, rows, stride});
      for (int j = 0; j < n; ++j) {
        const int e = data[experts + i + j];
        data[e] = rows;
        rows += stride ? stride : counts[e];
      }
      i += n;
    }
    hot_rows = rows;
    for (int e = 0; e < experts; ++e) {
      if (counts[e] <= 0 || counts[e] >= threshold) continue;
      data[e] = rows;
      for (int j = 0; j < counts[e]; j += 4)
        data.insert(data.end(), {e, rows + j, std::min(4, counts[e] - j)});
      rows += counts[e];
    }
  }
};

}  // namespace corex
}  // namespace coffin
