// Qwen-Image-2.1 standalone C++17 inference port (zero third-party dependencies).
//
// Modules:
//   * coffin/models/qwenimage/scheduler.hpp  FlowMatch Euler scheduler (dynamic shifting)
//   * coffin/models/qwenimage/vae.hpp        VAE encoder/decoder
//   * coffin/models/qwenimage/dit.hpp        single-stream DiT
//   * coffin/models/qwenimage/text.hpp       LLM encoder + Qwen3-VL vision tower / merger
//   * coffin/models/qwenimage/prompt.hpp     templates + SmartResize + patchify
//   * coffin/models/qwenimage/pipeline.hpp   T2I / I2I orchestration
//   * coffin/models/qwenimage/image_io.hpp   PPM / PNG encode-decode
#pragma once

#include "coffin/models/qwenimage/common.hpp"
#include "coffin/models/qwenimage/dit.hpp"
#include "coffin/models/qwenimage/image_io.hpp"
#include "coffin/models/qwenimage/pipeline.hpp"
#include "coffin/models/qwenimage/prompt.hpp"
#include "coffin/models/qwenimage/scheduler.hpp"
#include "coffin/models/qwenimage/text.hpp"
#include "coffin/models/qwenimage/vae.hpp"
