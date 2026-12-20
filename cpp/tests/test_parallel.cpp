// Coffin.cpp -- 分布式并行（TP / EP / PP）测试。
//
// 覆盖：配置校验、进程内总线集合通信（all-reduce / all-gather / all-to-all /
// barrier）、TP 稠密与 MoE 数值等价、EP MoE 数值等价、PP 流水等价，以及与
// LLMEngine 生成流程的接通。测试只依赖 tiny fixtures，不访问网络。

#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/model.hpp"
#include "coffin/parallel.hpp"
#include "coffin/qwen35.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace coffin;

namespace {

std::string fixture_dir(const std::string& sub) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/" + sub;
#else
  return "../tests/fixtures/" + sub;
#endif
}

int argmax(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) best = static_cast<int>(i);
  }
  return best;
}

// 每个 rank 的运行结果：末步 logits 与贪心 token 序列。
struct RankResult {
  std::vector<float> logits;
  std::vector<int> tokens;
};

// 构造 world 个 rank 的拓扑配置。
std::vector<ParallelConfig> make_cfgs(int world, int tp, int ep, int pp) {
  std::vector<ParallelConfig> cfgs(world);
  for (int r = 0; r < world; ++r) cfgs[r] = ParallelConfig{tp, ep, pp, r, world};
  return cfgs;
}

// 起 world 个线程跑同一过程；任一 rank 抛错则在主线程重抛。
template <class Fn>
std::vector<RankResult> run_world(const std::vector<ParallelConfig>& cfgs, Fn fn) {
  CommWorld world(cfgs);
  const int W = static_cast<int>(cfgs.size());
  std::vector<RankResult> out(W);
  std::vector<std::exception_ptr> errs(W);
  std::vector<std::thread> ths;
  ths.reserve(W);
  for (int r = 0; r < W; ++r) {
    ths.emplace_back([&, r]() {
      try {
        set_current_comm(&world.context(r));
        out[r] = fn(r);
      } catch (...) {
        errs[r] = std::current_exception();
      }
    });
  }
  for (auto& t : ths) t.join();
  for (const auto& e : errs) {
    if (e) std::rethrow_exception(e);
  }
  return out;
}

// 单 rank 模型封装：直接驱动 forward，不经过引擎调度。
struct LocalModel {
  std::unique_ptr<Qwen35> m;
  std::vector<int32_t> slots;

  LocalModel(const std::string& dir, const ParallelConfig& pc) {
    m = std::make_unique<Qwen35>(dir, 64, false, 1, pc);
    m->enable_paging(16, 8, 1);
    slots.assign(64, 0);
    for (int i = 0; i < 64; ++i) slots[i] = i;
  }

  std::vector<float> forward(const std::vector<int>& tok, int pos) {
    ForwardRequest req;
    req.tokens = tok;
    req.start_pos = pos;
    req.row = 0;
    req.slot_row = slots.data();
    return m->forward(req);
  }

  // 贪心解码：先过整条 prompt，再逐 token 走 steps 步。
  // PP 非末段前向返回空 logits（只把隐状态接力给下一段），这里跳过空结果，
  // 避免在空向量上取 argmax。
  RankResult greedy(const std::vector<int>& prompt, int steps) {
    RankResult res;
    std::vector<float> logits = forward(prompt, 0);
    for (int s = 0; s < steps; ++s) {
      if (!logits.empty()) res.tokens.push_back(argmax(logits));
      logits = forward({res.tokens.empty() ? 0 : res.tokens.back()},
                       static_cast<int>(prompt.size()) + s);
    }
    res.logits = logits;
    return res;
  }
};

const std::vector<int> kPrompt = {1, 2, 3, 4, 5};
constexpr int kSteps = 12;

}  // namespace

// ---------------------------------------------------------------------------
// 配置校验
// ---------------------------------------------------------------------------

TEST(parallel_config_default_is_single) {
  ParallelConfig c;
  CHECK(c.single());
  CHECK_EQ(c.world, 1);
  CHECK_EQ(std::string(c.mode()), "single");
  CHECK(c.valid(nullptr));
}

TEST(parallel_config_rejects_bad_composition) {
  // world != tp*ep*pp。
  ParallelConfig c{2, 1, 1, 0, 3};
  CHECK(!c.valid(nullptr));
  CHECK_THROWS(c.validate());

  // rank 越界。
  ParallelConfig c2{2, 1, 1, 5, 2};
  CHECK(!c2.valid(nullptr));
  CHECK_THROWS(c2.validate());

  // 合法组合：纯 TP / 纯 EP / 纯 PP。
  CHECK(make_cfgs(2, 2, 1, 1)[0].valid(nullptr));
  CHECK(make_cfgs(2, 1, 2, 1)[0].valid(nullptr));
  CHECK(make_cfgs(2, 1, 1, 2)[0].valid(nullptr));
}

// ---------------------------------------------------------------------------
// 集合通信
// ---------------------------------------------------------------------------

TEST(collectives_all_reduce_sum) {
  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    auto comm = current_comm();
    std::vector<float> in = (r == 0) ? std::vector<float>{1, 2, 3}
                                     : std::vector<float>{10, 20, 30};
    std::vector<float> o;
    comm->all_reduce_sum(in, o);
    return RankResult{o, {}};
  });
  const std::vector<float> expected = {11.0f, 22.0f, 33.0f};
  CHECK_VEC_NEAR(out[0].logits, expected, 1e-6f);
  CHECK_VEC_NEAR(out[1].logits, expected, 1e-6f);
}

TEST(collectives_all_gather_ordered) {
  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    auto comm = current_comm();
    std::vector<float> in = (r == 0) ? std::vector<float>{1, 2}
                                     : std::vector<float>{3, 4};
    std::vector<float> o;
    comm->all_gather(in, o);
    return RankResult{o, {}};
  });
  const std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};
  CHECK_VEC_NEAR(out[0].logits, expected, 1e-6f);
  CHECK_VEC_NEAR(out[1].logits, expected, 1e-6f);
}

TEST(collectives_all_to_all_block_exchange) {
  // rows=4, width=2：rank r 把第 r 行块发给对应 rank；输出按 rank 顺序拼回。
  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    auto comm = current_comm();
    std::vector<float> in = (r == 0) ? std::vector<float>{1, 1, 2, 2}
                                     : std::vector<float>{3, 3, 4, 4};
    std::vector<float> o;
    comm->all_to_all(in, 2, 2, o);
    return RankResult{o, {}};
  });
  // 标准 all-to-all：rank0 收源0 块0 + 源1 块0；rank1 收源0 块1 + 源1 块1。
  const std::vector<float> expected0 = {1.0f, 1.0f, 3.0f, 3.0f};
  const std::vector<float> expected1 = {2.0f, 2.0f, 4.0f, 4.0f};
  CHECK_VEC_NEAR(out[0].logits, expected0, 1e-6f);
  CHECK_VEC_NEAR(out[1].logits, expected1, 1e-6f);
}

TEST(collectives_barrier_rendezvous) {
  auto cfgs = make_cfgs(2, 2, 1, 1);
  run_world(cfgs, [&](int /*r*/) {
    auto comm = current_comm();
    comm->barrier();
    comm->barrier();
    return RankResult{};
  });
}

// ---------------------------------------------------------------------------
// TP：张量并行数值等价
// ---------------------------------------------------------------------------

TEST(tp_dense_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35");
  LocalModel ref(dir, ParallelConfig{});
  const RankResult ref_res = ref.greedy(kPrompt, kSteps);

  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    return m.greedy(kPrompt, kSteps);
  });

  // 硬性口径：贪心 token 必须全等。logits 允许一定余量（极小随机权重下，
  // 头/通道切分带来的激活残差大于纯 fp32 舍入）；数值等价以 token 一致性为准。
  CHECK_EQ(out[0].tokens, ref_res.tokens);
  // 同一层间算术下 TP 只应引入 fp32 加法结合律级别的舍入差。
  CHECK_VEC_NEAR(out[0].logits, ref_res.logits, 1e-4f);
}

TEST(tp_moe_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35_moe");
  LocalModel ref(dir, ParallelConfig{});
  const RankResult ref_res = ref.greedy(kPrompt, kSteps);

  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    return m.greedy(kPrompt, kSteps);
  });

  // TP 下专家按中间维切分，全归约后应与单 rank 等价。
  CHECK_EQ(out[0].tokens, ref_res.tokens);
  CHECK_VEC_NEAR(out[0].logits, ref_res.logits, 1e-4f);
}

// ---------------------------------------------------------------------------
// EP：专家并行数值等价（含空选区 / 负载不均不崩）
// ---------------------------------------------------------------------------

TEST(ep_moe_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35_moe");
  LocalModel ref(dir, ParallelConfig{});
  const RankResult ref_res = ref.greedy(kPrompt, kSteps);

  auto cfgs = make_cfgs(2, 1, 2, 1);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    return m.greedy(kPrompt, kSteps);
  });

  // 末段（rank1）归约出完整 routed 输出；与单 rank 对齐。
  CHECK_EQ(out[1].tokens, ref_res.tokens);
  CHECK_VEC_NEAR(out[1].logits, ref_res.logits, 1e-2f);
}

// ---------------------------------------------------------------------------
// PP：流水线并行数值等价
// ---------------------------------------------------------------------------

TEST(pp_dense_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35");
  LocalModel ref(dir, ParallelConfig{});
  const std::vector<float> ref_logits = ref.forward(kPrompt, 0);

  auto cfgs = make_cfgs(2, 1, 1, 2);
  // 一次前向（整条 prompt）即可隔离层切分与激活接力的正确性：
  // 末段 rank1 持有 final norm 与 lm_head，返回完整 logits。
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    RankResult rr;
    rr.logits = m.forward(kPrompt, 0);
    return rr;
  });

  CHECK_EQ(argmax(out[1].logits), argmax(ref_logits));
  CHECK_VEC_NEAR(out[1].logits, ref_logits, 1e-4f);
}

TEST(tp_ep_combo_equivalence) {
  // 2x2 组合：TP 组（同 ep 坐标的 2 个 rank）与 EP 组（同 tp 坐标的 2 个 rank）
  // 必须各归各的子组归约，不能把 world 内 4 个 rank 全加在一起。
  const std::string dir = fixture_dir("tiny_qwen35_moe");
  LocalModel ref(dir, ParallelConfig{});
  const RankResult ref_res = ref.greedy(kPrompt, kSteps);

  auto cfgs = make_cfgs(4, 2, 2, 1);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    return m.greedy(kPrompt, kSteps);
  });
  for (int r = 0; r < 4; ++r) {
    CHECK_EQ(out[r].tokens, ref_res.tokens);
    CHECK_VEC_NEAR(out[r].logits, ref_res.logits, 1e-4f);
  }
}

TEST(tp_pp_combo_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35");
  LocalModel ref(dir, ParallelConfig{});
  const std::vector<float> ref_logits = ref.forward(kPrompt, 0);

  auto cfgs = make_cfgs(4, 2, 1, 2);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    RankResult rr;
    rr.logits = m.forward(kPrompt, 0);
    return rr;
  });
  // pp_rank 1 的两个 TP rank（rank 2、3）都持有完整的末段输出。
  CHECK_VEC_NEAR(out[2].logits, ref_logits, 1e-4f);
  CHECK_VEC_NEAR(out[3].logits, ref_logits, 1e-4f);
}

TEST(ep_pp_combo_equivalence) {
  const std::string dir = fixture_dir("tiny_qwen35_moe");
  LocalModel ref(dir, ParallelConfig{});
  const std::vector<float> ref_logits = ref.forward(kPrompt, 0);

  auto cfgs = make_cfgs(4, 1, 2, 2);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    RankResult rr;
    rr.logits = m.forward(kPrompt, 0);
    return rr;
  });
  CHECK_VEC_NEAR(out[2].logits, ref_logits, 1e-4f);
  CHECK_VEC_NEAR(out[3].logits, ref_logits, 1e-4f);
}

TEST(tp_ep_pp_combo_equivalence) {
  // 三维全开（world=8）：PP 两段各自内部做 TP/EP 子组归约，段间只接力激活。
  const std::string dir = fixture_dir("tiny_qwen35_moe");
  LocalModel ref(dir, ParallelConfig{});
  const std::vector<float> ref_logits = ref.forward(kPrompt, 0);

  auto cfgs = make_cfgs(8, 2, 2, 2);
  auto out = run_world(cfgs, [&](int r) {
    LocalModel m(dir, cfgs[r]);
    RankResult rr;
    rr.logits = m.forward(kPrompt, 0);
    return rr;
  });
  // pp_rank 1 的四个 TP×EP rank（4..7）都持有完整末段输出。
  for (int r = 4; r < 8; ++r) {
    CHECK_VEC_NEAR(out[r].logits, ref_logits, 1e-4f);
  }
}

// ---------------------------------------------------------------------------
// 与 LLMEngine 生成流程接通（TP=2 世界内各 rank 引擎锁步生成）
// ---------------------------------------------------------------------------

TEST(engine_tp_integration) {
  const std::string dir = fixture_dir("tiny_qwen35");

  // 参考单卡引擎。
  EngineConfig ref_cfg;
  ref_cfg.max_seq = 64;
  ref_cfg.block_size = 8;
  ref_cfg.num_blocks = 16;
  ref_cfg.prefix_cache = true;
  ref_cfg.prefill_quantum = 8;
  ref_cfg.max_num_batched_tokens = 8;
  ref_cfg.snapshots = 4;
  ref_cfg.snapshot_interval = 16;

  LLMEngine ref_engine(ref_cfg, create_model(dir, 64, false, 1));
  ref_engine.build();
  SamplingParams sp;
  sp.temperature = 0.0;
  sp.max_tokens = kSteps;
  const auto ref_tokens = ref_engine.generate(kPrompt, sp);

  auto cfgs = make_cfgs(2, 2, 1, 1);
  auto out = run_world(cfgs, [&](int r) {
    EngineConfig ec = ref_cfg;
    LLMEngine engine(ec, create_model(dir, 64, false, 1, "", cfgs[r]));
    engine.build();
    SamplingParams p;
    p.temperature = 0.0;
    p.max_tokens = kSteps;
    auto tokens = engine.generate(kPrompt, p);
    RankResult res;
    res.tokens = std::move(tokens);
    return res;
  });

  CHECK_EQ(out[0].tokens, ref_tokens);
}
