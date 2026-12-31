// Coffin.cpp -- 请求级多模态编排：解码图像、跑视觉塔、展开占位符并组装 MMInput。
//
// 对应 Python ``serving/runtime_parts.py`` 的 ``_prepare_mm``：把 OpenAI 层抽出的
// 图像片段送进模型自带的视觉塔，得到与 prompt 占位区间对齐的嵌入与 mRoPE 位置。
#pragma once

#include "coffin/mm.hpp"
#include "coffin/protocol.hpp"
#include "coffin/models/qwen35/qwen35.hpp"
#include "coffin/tokenizer.hpp"

#include <memory>
#include <vector>

namespace coffin {

class Qwen4Exp;

struct PreparedMM {
  std::shared_ptr<MMInput> mm;       // 纯文本请求为空
  std::vector<int> prompt_ids;      // 占位符展开后的 prompt token
};

// 为一组图像片段准备多模态输入。无图像时原样返回 prompt ids、空 mm。
//
// @param images: OpenAI 层抽出的图像片段（base64 + mime）。
// @param model: 具体模型（须带视觉塔；无视觉时抛可读错误）。
// @param tok: 请求分词器，用于占位符 id 校验。
// @param prompt_ids: 编码后的 prompt token（含图像占位符）。
// @param limits: 解码/像素限额。
// @param vision_int8: 视觉塔 2D 权重是否保留 int8（对齐 Python ``--vision-int8``）。
// @throws std::runtime_error: 无视觉塔、解码失败或几何不一致。
PreparedMM prepare_request_mm(const std::vector<ImagePart>& images, Qwen35& model,
                              const Tokenizer& tok, std::vector<int> prompt_ids,
                              const ServerLimits& limits, bool vision_int8 = false);

// Qwen4-Exp / Qwen4-35B-A3B overload (same semantics, q4exp::VisionConfig).
PreparedMM prepare_request_mm(const std::vector<ImagePart>& images, Qwen4Exp& model,
                              const Tokenizer& tok, std::vector<int> prompt_ids,
                              const ServerLimits& limits, bool vision_int8 = false);

}  // namespace coffin
