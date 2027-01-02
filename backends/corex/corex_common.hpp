// @file corex_common.hpp
// @brief Include prelude shared by every CoreX backend translation unit.
//
// The CoreX host layer used to live in one src/backend_corex.cpp. It is split
// into the files below so a change touches one concern instead of a 7k-line
// boundary; this header keeps the include list in a single place.
//
// Dependency direction (no cycles, lower layers never include upper ones):
//   corex_common.hpp -> corex_types.hpp -> corex_cublas.hpp -> corex_backend.hpp
//   -> runner_qwen35.hpp / runner_qwen4_vision.hpp -> runner_qwen4.hpp
//   -> corex_tp_comm.hpp -> runner_qwen4_tp.hpp -> corex_factory.cpp

#pragma once

#include "coffin/backend_accel.hpp"
#include "coffin/dtype.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/mm.hpp"
#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"
#include "coffin/ops.hpp"
#include "coffin/quant.hpp"
#include "coffin/weight_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef COFFIN_HAVE_COREX

#include <dlfcn.h>

#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"
#include "coffin/corex/q4_expert_plan.h"

#endif  // COFFIN_HAVE_COREX
