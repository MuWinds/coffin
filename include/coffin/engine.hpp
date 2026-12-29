// Coffin.cpp -- request-driven inference engine (ports engine/{config,sequence,scheduler,llm_engine}.py).
#pragma once

#include "coffin/block_manager.hpp"
#include "coffin/mm.hpp"
#include "coffin/model.hpp"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace coffin {

struct EngineConfig {
  std::string model_dir;
  std::string architecture;
  int max_seq = 4096;
  bool quant = true;
  bool prefix_cache = true;
  int block_size = 64;
  int num_blocks = -1;          // -1 -> ceil(max_seq / block_size) (single sequence's worth)
  int snapshots = 8;            // per-path cap on linear-state checkpoints
  int max_state_snapshots = 32; // global LRU cap of checkpoints held by the radix tree
  int snapshot_interval = 2048; // token interval between linear-state snapshots (rounded up to whole blocks)
  int chunk = 2048;             // prefill chunk size for the dense path
  int prefill_quantum = 2048;   // per-step token budget for paged prefill
  int max_num_seqs = 1;         // > 1 enables the paged batched scheduler
  int max_num_batched_tokens = 2048;
  bool graph = false;           // kept for config parity; CPU backend has no graph capture
  int spec_k = 0;               // 投机解码草稿宽度：每轮主模型校验 K+1 个 token；0 表示关闭
  int spec_min_ctx = 0;         // 上下文达到该长度后才走投机步；0 表示总是允许（对齐 Python spec_min_ctx）
  double max_seconds = 0.0;     // per-request timeout (0 = none)

  // 持久化前缀缓存：把 KV 块镜像 + 线性状态检查点 + 前缀清单落盘（跨重启命中）。
  // disk_cache_dir 为空则关闭；disk_cache_ttl_hours 是条目存活上限（默认 72h，
  // <=0 不过期）；disk_cache_max_gb 是磁盘占用上限（<=0 不限，超出按最旧条目淘汰）。
  std::string disk_cache_dir;
  double disk_cache_ttl_hours = 72.0;
  double disk_cache_max_gb = 16.0;

  // Resolves num_blocks and clamps derived fields.
  void finalize();
};

struct SamplingParams {
  double temperature = 0.0;   // 0 = greedy argmax
  int max_tokens = 64;        // completion tokens to generate
  bool ignore_eos = false;
  std::set<int> eos;          // empty -> engine eos set
  double top_p = 1.0;
  int top_k = 0;
  double min_p = 0.0;          // vLLM min-p nucleus floor; 0 = disabled
  double presence_penalty = 0.0;
  double frequency_penalty = 0.0;  // OpenAI/vLLM: subtract p * count(x) over the penalty window
  double repetition_penalty = 1.0;  // OpenAI/vLLM/llama.cpp: >1 divides positive logits / multiplies negative
  int no_repeat_ngram_size = 0;     // llama.cpp style: forbid tokens completing a repeated n-gram; 0 = off
  std::vector<std::string> stop;    // OpenAI stop strings (server layer truncates on match)
  double deadline = 0.0;      // absolute std::chrono::steady_clock seconds; 0 = none
  // 确定性随机种子；0 表示用引擎级随机源播种。同一引擎内相同 seed 的两条序列各用
  // 各自的 RNG 流，复跑同一 seed 可复现相同采样结果。
  uint64_t seed = 0;
};

enum class SequenceStatus { WAITING, PREFILLING, RUNNING, PREEMPTED, FINISHED };

// One request. Pointers returned by LLMEngine::add_request stay valid until the
// engine is destroyed (finished sequences are kept for result inspection).
struct Sequence {
  int id = 0;
  SequenceStatus status = SequenceStatus::WAITING;
  std::vector<int> token_ids;       // prompt followed by generated tokens
  int num_prompt_tokens = 0;
  int num_cached_tokens = 0;        // how many tokens are already processed (KV/state present)
  int matched = 0;                  // prefix-cache tokens reused
  int prefill_cursor = 0;           // tokens of the prompt already fed through prefill
  bool prefill_started = false;
  double prefill_s = 0.0;
  SamplingParams params;
  std::vector<int> block_table;
  // 模型状态行号；-1 表示尚未认领到行（准入时分配，结束/抢占后归还）。
  int row = -1;
  bool has_stop_reason = false;
  std::string stop_reason;          // "length" | "eos" | "timeout"

  // 调度器记账：最近一次被排进批里的步号、累计被抢占次数、最近一次被抢占的步号。
  int last_scheduled_step = 0;
  int preempt_count = 0;
  int preempted_step = -1;

  int num_tokens() const { return static_cast<int>(token_ids.size()); }
  int num_generated() const { return static_cast<int>(token_ids.size()) - num_prompt_tokens; }
  bool finished() const { return status == SequenceStatus::FINISHED; }

  // 该请求的多模态载荷；纯文本为 nullptr。随序列一起抢占/恢复，不跨请求共享可变状态。
  std::shared_ptr<const MMInput> mm;
};

// 采样惩罚回看窗口：最近 1024 个 token（对齐 Python Sequence.penalty_ids）。
std::vector<int> penalty_window_ids(const Sequence& s);

struct EngineEvent {
  Sequence* seq = nullptr;
  int token = -1;
  bool has_token = false;
  bool finished = false;
};

// Single-threaded engine: one step() is one scheduler iteration (chunked prefill of
// queued prompts + one decode token for running sequences). Callers must not call
// add_request() concurrently with step(); the server layer serialises them.
class LLMEngine {
 public:
  LLMEngine(const EngineConfig& cfg, std::unique_ptr<Model> model);
  ~LLMEngine();
  LLMEngine(const LLMEngine&) = delete;
  LLMEngine& operator=(const LLMEngine&) = delete;

  // Enables paging / builds internal structures. Must be called once before step().
  void build();

  Sequence* add_request(const std::vector<int>& token_ids,
                        const SamplingParams& params = SamplingParams());
  // 带多模态载荷的准入入口；旧签名行为不变（等价于 mm=nullptr 的纯文本请求）。
  Sequence* add_request(const std::vector<int>& token_ids, const SamplingParams& params,
                        std::shared_ptr<const MMInput> mm);

  // Runs one engine iteration. Returns emitted events: a new token for every
  // sequence that sampled one, and a finished event when a sequence retires.
  std::vector<EngineEvent> step();

  // Convenience: add_request + loop step() until the sequence finishes.
  // Returns generated tokens (prompt excluded).
  std::vector<int> generate(const std::vector<int>& prompt_tokens,
                            const SamplingParams& params,
                            std::string* stop_reason = nullptr);
  // 带多模态载荷的便捷入口。
  std::vector<int> generate(const std::vector<int>& prompt_tokens,
                            const SamplingParams& params,
                            std::shared_ptr<const MMInput> mm,
                            std::string* stop_reason = nullptr);

  // 逐 token 回调便捷入口：每产出一个 token 就调用一次 ``on_token``；其余语义与
  // 无回调的重载一致。回调为空时退化为普通 generate。
  std::vector<int> generate(const std::vector<int>& prompt_tokens,
                            const SamplingParams& params,
                            std::function<void(int token)> on_token,
                            std::string* stop_reason = nullptr);
  std::vector<int> generate(const std::vector<int>& prompt_tokens,
                            const SamplingParams& params,
                            std::shared_ptr<const MMInput> mm,
                            std::function<void(int token)> on_token,
                            std::string* stop_reason = nullptr);

  // 驱动引擎直到 ``seq`` 结束；只把属于该序列的 token 交给 ``on_token``，其他序列
  // 的事件被滤掉。``seq`` 必须事先由 add_request 排入队列。
  void stream(Sequence* seq, std::function<void(int token)> on_token);

  // 中止一条在跑的序列（比如 HTTP 客户端中途断开）：把已算好的前缀尽量留在
  // prefix cache，归还 KV 块与解码行，stop_reason 记为 "abort"。
  void abort(Sequence* seq);

  void clear_prefix_cache();
  void set_eos(const std::set<int>& eos);
  const std::set<int>& eos() const;

  size_t num_unfinished() const;
  const EngineConfig& config() const;
  Model* model() const;
  Model& model_ref();

  struct Stats {
    int n_requests = 0;
    int n_prompt_tokens = 0;
    int n_generated = 0;
    int n_preempted = 0;
    int blocks_used = 0;
    int blocks_total = 0;
    int cached_blocks = 0;
    int snapshots = 0;
    int evicted_blocks = 0;
    double snapshot_mib = 0.0;
    int last_matched = 0;
    // 投机解码统计：spec_steps 为跑过投机校验的轮数，spec_drafted 为累计草稿
    // 份数，spec_accepted 为累计被主模型接受的草稿数。
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
  };
  Stats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace coffin