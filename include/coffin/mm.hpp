// Coffin.cpp -- 多模态（图像）输入值类型与叶子辅助函数。
//
// 对应 Python ``utils/mm_input.py``：一个带图请求由视觉塔嵌入、三维 mRoPE 位置、
// ``rope_delta``、媒体 digest 与占位区间描述。引擎序列挂一份本结构，模型在前向
// 时按绝对 prompt 位置切片注入；基数前缀树用 digest 派生的媒体 id 给块键加盐。
//
// Module: coffin/mm。夹在视觉塔与文本模型之间：引擎调度读 spans/digest，模型前向
// 读 embeds/positions，缓存层读 media id。这里只依赖标准库，不引入模型或缓存模块。
//
// Constraints:
//   * ``embeds`` 按 prompt 绝对位置索引，绝不用图像内偏移：分块预填充可能从图像
//     中间开始，局部偏移会灌进错误的行。
//   * ``positions`` 携带整个 prompt 的 ``[3, prompt_len]``，一个分块的位置无法从
//     该分块自己的 token 推出来。
//   * 有图像区间时 digest 必须非空：否则两张尺寸相同的不同图会共用块键，缓存把
//     一张图的 KV 交给另一张。
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace coffin {

// Qwen3.5 图像占位 token（``<|image_pad|>``），与 Python 常量对齐。
constexpr int kImageTokenId = 248056;

// 一张图像在 prompt 里的绝对 ``[start, end)`` 占位 token 区间。
using ImageSpan = std::pair<int, int>;

// 多模态（图像）输入载荷。纯文本请求持空实例（``spans`` 为空），与 Python
// ``mm=None`` 对齐。
struct MMInput {
  // ``[total_image_tokens, hidden]`` 行优先的图像嵌入，按 prompt 顺序排列。
  std::vector<float> embeds;
  // ``[n_img, 3]`` 展平的 ``(t, h, w)`` patch 网格，按 prompt 顺序。
  std::vector<int> grid_thw;
  // ``[3, prompt_len]`` 行优先 mRoPE 位置，三段依次为 T/H/W 轴。
  std::vector<int> positions;
  // prompt token 总数（不含生成的 token）。
  int prompt_len = 0;
  // ``max(positions) + 1 - prompt_len``；纯文本为 0。
  int rope_delta = 0;
  // 图像内容 digest（十六进制 SHA-256）；空串表示纯文本。
  std::string digest;
  // 每张图的绝对占位区间，按 prompt 顺序。
  std::vector<ImageSpan> spans;

  // 是否带图像。
  bool has_image() const { return !spans.empty(); }
  // 图像数量。
  int num_images() const { return static_cast<int>(spans.size()); }
  // 占位 token 总数（spans 长度之和）。
  int num_image_tokens() const;
  // 嵌入行宽（hidden）；无图像为 0。
  int hidden() const;

  // 校验几何与 digest：嵌入行数与占位长度一致、位置宽度等于 prompt_len、
  // 有区间时 digest 非空。非法输入抛 ``std::runtime_error``。
  void validate() const;
};

// 找 ``input_ids`` 里 ``image_token_id`` 的连续绝对区间。
//
// @param input_ids: prompt 的 token id 序列。
// @param image_token_id: 当作占位符的 id（对应配置的 ``image_token_id``）。
// @return 每段一个 ``(start, end)``，按 prompt 顺序；无占位符为空（纯文本）。
std::vector<ImageSpan> find_image_spans(const std::vector<int>& input_ids,
                                        int image_token_id);

// 计算带图像区间 prompt 的三维 mRoPE 位置与 ``rope_delta``。
//
// 复刻 ``Qwen3_5Model.get_rope_index``：文本段三轴取同一游标值；图像段 T 停在游标、
// H/W 在合并后的网格上跑，随后游标前进 ``max(h, w) // spatial_merge``。
//
// @param spans: ``find_image_spans`` 给出的图像区间，按 prompt 顺序。
// @param grid_thw: 与 ``spans`` 对齐的 ``(t, h, w)`` 网格，展平长度 ``3*num_images``。
// @param prompt_len: prompt token 总数。
// @param spatial_merge: 视觉塔 patch 合并倍数；网格除以它得到 LLM 侧网格。
// @return ``(positions, rope_delta)``：``positions`` 为 ``[3, prompt_len]`` 行优先。
// @throws std::runtime_error: 占位符段长度与合并后网格对不上（模板/处理器不匹配）。
std::pair<std::vector<int>, int> mrope_positions(
    const std::vector<ImageSpan>& spans, const std::vector<int>& grid_thw,
    int prompt_len, int spatial_merge = 2);

// 图像载荷字节的稳定内容哈希。
//
// 刻意哈希编码后的图像字节而不是像素：客户端原样发来的内容不需要解码，同一张图
// 的两份不同编码会被当作不同媒体（对 KV 缓存是保守选择）。每个长度先于其字节参与
// 哈希，两个载荷因此无法拼成同一个哈希。
//
// @param chunks: 收到的图像载荷，按 prompt 顺序。
// @return 十六进制 SHA-256；无图像时为 ``""``。
std::string image_digest(const std::vector<std::vector<unsigned char>>& chunks);

// 为 digest 对应请求里的第 ``index`` 张图算一个稳定的正整数 int64。
//
// 跨请求稳定（同样字节 + 同样位置得到同样 id），随内容不同而不同，且永远不是 0
// （0 留给文本）。算法与 Python ``cache/radix_cache.py:media_id`` 一致：
// SHA-256(``"{digest}#{index}"``) 前 8 字节，清最高位、最低位强制为 1。
int64_t media_id_for(const std::string& digest, int index);

// 由 digest + spans 生成每 token 的媒体 id（0 = 文本），长度等于 ``mm.prompt_len``。
// 基数树拿它给块键加盐：不同图片的相同占位 token 不会命中同一前缀。
std::vector<int64_t> media_ids(const MMInput& mm);

// 组装并校验一份 ``MMInput``：从 tokens 算 spans、位置与 rope_delta，挂载嵌入与
// digest。嵌入行数必须等于 spans 总占位长度。
//
// @param tokens: 整个 prompt 的 token id。
// @param embeds: 视觉塔输出（或调用方提供）的 ``[N, hidden]`` 行优先嵌入。
// @param grid_thw: 与图像区间对齐的 ``(t, h, w)`` 网格。
// @param image_token_id: 占位符 id。
// @param spatial_merge: 视觉塔 patch 合并倍数。
// @param digest: 内容 digest（十六进制）；无图像可传空串。
// @return 校验通过的 ``MMInput``。
// @throws std::runtime_error: 几何不一致或有区间而 digest 为空。
MMInput make_mm(const std::vector<int>& tokens, const std::vector<float>& embeds,
                const std::vector<int>& grid_thw, int image_token_id,
                int spatial_merge, const std::string& digest);

// 取 prompt 位置 ``[start, end)`` 与各图像区间的重叠嵌入。
//
// 返回 ``[overlap_tokens, hidden]`` 行优先；重叠为 0 时返回空向量。分块横跨两张图
// 时按 prompt 顺序拼接。
std::vector<float> slice_embeds(const MMInput& mm, int start, int end);

// 合成单个 token 的三轴 mRoPE cos/sin（步长 3 交错，``sections`` 为 T/H/W 频率数）。
//
// 与 Python ``ops/mrope.py:mrope_cos_sin`` 对齐：一半频率先取 T，再由 H/W 覆写各自
// 交错的位置；最终 ``cat(half, half)`` 布局，与一维 ``rope_apply`` 的 rotate_half 配对一致。
//
// @param t/h/w: 该 token 的三轴 mRoPE 位置。
// @param inv_freq: 共享频率轴 ``[half]``，``theta^-(j/half)``。
// @param half: 每半频率数 = ``rotary_dim / 2``。
// @param sections: T/H/W 各占频率数（合计应为 half）。
// @param cos_out/sin_out: 输出 ``[2*half]``，调用方分配。
void mrope_cos_sin(int64_t t, int64_t h, int64_t w, const float* inv_freq, int half,
                   const std::vector<int64_t>& sections, float* cos_out,
                   float* sin_out);

// 最小图像前端（可选；调用方也可直接传入 embeddings）

// 由解码后的 RGB 像素切 patch 并按 Qwen 视觉标准归一化，返回 ``[n_patches, patch_dim]``
// 行优先，顺序与视觉塔 ``forward(pixel_values, grid_thw)`` 期望一致：
//   * 每行内部布局 ``(C, T, ph, pw)``，静态图的时间维把同一帧复制 ``temporal_patch_size``
//     次（与 Qwen processor / PatchEmbed Conv3d 一致）；
//   * 行序是 merge 块顺序 ``(block_row, block_col, intra_r, intra_c)``，当
//     ``spatial_merge_size == 1`` 时退化为普通行主序。
//
// 注意：这里只做整图切片 + 归一化；按长宽比 resize / 补边 / 多帧堆叠等预处理仍在
// processor 侧完成。尺寸必须是 ``patch_size``、``spatial_merge_size`` 的整数倍。
//
// @param rgb: HWC 像素缓冲（RGB 三通道）。
// @param width/height: 图像宽高（像素）。
// @param channels: 通道数（必须为 3）。
// @param patch_size: 空间 patch 边长。
// @param temporal_patch_size: 时间 patch 边长（静态图取 1；真实 Qwen 配置为 2）。
// @param spatial_merge_size: 2x2 合并边长，决定行序。
// @return 展平的 patch 张量。
// @throws std::runtime_error: 通道不符或尺寸不被 patch/merge 整除。
std::vector<float> pixel_values_from_rgb(const unsigned char* rgb, int width, int height,
                                         int channels, int patch_size,
                                         int temporal_patch_size,
                                         int spatial_merge_size = 1);

// 由图像尺寸得到单帧网格 ``(t, h, w)``，t 恒为 1；h/w 为 patch 网格行列数。
std::vector<int> grid_from_image(int width, int height, int patch_size,
                                 int temporal_patch_size);

// 把每个占位符段按对应网格展开成合并后 patch 数目的图像 token。
//
// 对齐 Python 处理器：单张图一个 ``<|image_pad|>`` 占位符替换成 ``t*h*w/(merge^2)``
// 个重复占位 token。``grid_thw`` 顺序与占位段顺序一致；返回展开后的 id 序列。
std::vector<int> expand_image_tokens(const std::vector<int>& tokens,
                                     const std::vector<int>& grid_thw,
                                     int image_token_id, int spatial_merge);

}  // namespace coffin
