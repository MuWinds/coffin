// Qwen-Image-2.1 standalone C++17 inference port (zero third-party dependencies).
//
// Modules:
//   * qwenimage/scheduler.hpp  FlowMatch Euler scheduler (dynamic shifting)
//   * qwenimage/vae.hpp        VAE encoder/decoder
//   * qwenimage/dit.hpp       single-stream DiT
//   * qwenimage/text.hpp      plain LLM text encoder (vision tower = P1 gap)
//   * qwenimage/prompt.hpp    templates + SmartResize
//   * qwenimage/pipeline.hpp  T2I / I2I orchestration
//   * qwenimage/image_io.hpp  PPM / PNG encode-decode
#pragma once

#include "coffin/qwenimage/common.hpp"
#include "coffin/qwenimage/dit.hpp"
#include "coffin/qwenimage/image_io.hpp"
#include "coffin/qwenimage/pipeline.hpp"
#include "coffin/qwenimage/prompt.hpp"
#include "coffin/qwenimage/scheduler.hpp"
#include "coffin/qwenimage/text.hpp"
#include "coffin/qwenimage/vae.hpp"
