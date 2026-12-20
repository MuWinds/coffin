// @file parallel.hpp
// @brief 分布式并行配置与跨 rank 通信上下文（TP / EP / PP）。
//
// Module: coffin/engine。模型族（qwen35 / qwen4exp）在构建与前向时取用本模块的
// 配置与通信件；本模块不反向依赖任何模型族。
//
// Constraints:
//   * 未配置并行（world == 1）时所有通信件退化为本地直拷，行为与现有单卡路径一致。
//   * 默认传输为进程内多 rank 线程总线（互斥锁 + 条件变量），便于在无集群环境下
//     跑数值等价测试；接口预留了 socket 等其它传输的扩展位。
//   * 集合通信是同步阻塞的：对等 rank 未到达时调用方等待，超时或对端报错会向
//     所有等待 rank 传播同一条异常信息。
//   * 零第三方依赖，只用 C++17 标准库。

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace coffin {

// 三维并行拓扑配置：张量并行 tp、专家并行 ep、流水线并行 pp。
//
// 三者正交划分：world == tp * ep * pp。rank 的分解为
// ``tp_rank = rank % tp``，``ep_rank = (rank / tp) % ep``，
// ``pp_rank = rank / (tp * ep)``。
struct ParallelConfig {
  int tp = 1;     // 张量并行度（按注意力头 / MLP 通道切分）
  int ep = 1;     // 专家并行度（按专家号切分 routed experts）
  int pp = 1;     // 流水线并行度（按 decoder 层切分 stage）
  int rank = 0;   // 本 rank 编号，区间 [0, world)
  int world = 1;  // 参与进程总数

  // 单卡退化：未开任何并行。
  bool single() const { return world == 1; }

  int tp_rank() const { return world <= 1 ? 0 : rank % tp; }
  int ep_rank() const { return world <= 1 ? 0 : (rank / tp) % ep; }
  int pp_rank() const { return world <= 1 ? 0 : rank / (tp * ep); }

  // 主导拓扑：pp > ep > tp 的优先级用于选择前向数据面。
  const char* mode() const;

  // 校验合法性；合法返回 true，非法时把可读原因写入 err。
  bool valid(std::string* err) const;
  // 校验；非法抛 std::runtime_error，信息可直接给用户看。
  void validate() const;
};

// 从环境变量读取覆盖项：COFFIN_TP / COFFIN_EP / COFFIN_PP / COFFIN_RANK /
// COFFIN_WORLD。未设置的变量保留入参默认值。环境变量非法数值时抛异常。
ParallelConfig parallel_config_from_env(ParallelConfig cfg = {});

// 跨 rank 通信上下文，每个 rank 持有一个实例。所有集合通信同步阻塞直到对等
// rank 到达；单卡世界下为本地直拷空实现。
class CommContext {
 public:
  virtual ~CommContext() = default;

  virtual int rank() const = 0;
  virtual int world_size() const = 0;

  // 全归约求和：in [n] 逐元素求和到 out [n]，fp32 累加避免窄化丢尾数。
  virtual void all_reduce_sum(const std::vector<float>& in,
                              std::vector<float>& out) = 0;

  // 按拓扑子组做全归约：TP 组只汇总同一流水段/同一 EP 组内的 TP rank；EP 组
  // 只汇总同一流水段/同一 TP rank 上的专家并行 rank。默认退化为全局 all_reduce，
  // 供单维并行（纯 TP / 纯 EP）与本地单卡复用。
  virtual void all_reduce_tp(const std::vector<float>& in,
                             std::vector<float>& out, const ParallelConfig& pc);
  virtual void all_reduce_ep(const std::vector<float>& in,
                             std::vector<float>& out, const ParallelConfig& pc);

  // 全收集：in [n] 拼为 out [world * n]，按 rank 0..world-1 顺序排列。
  virtual void all_gather(const std::vector<float>& in,
                          std::vector<float>& out) = 0;

  // 全互换：in 按行切成 world 块，第 i 块发给 rank i；out 按 rank 顺序拼回。
  // rows 必须能被 world 整除，width 为每行宽度。
  virtual void all_to_all(const std::vector<float>& in, int rows, int width,
                          std::vector<float>& out) = 0;

  // 屏障：所有 rank 到达后同时放行。
  virtual void barrier() = 0;

  // 从 root rank 广播一段向量；非 root 用收到的内容覆盖 buf。
  virtual void broadcast(std::vector<float>& buf, int root) = 0;

  // 流水线点对点：把 payload 发给 dst rank；阻塞到对端收下。
  virtual void relay_send(const std::vector<float>& payload, int dst);
  // 流水线点对点：从 src rank 收一块激活到 out。
  virtual void relay_recv(std::vector<float>& out, int src);
};

// 进程内多 rank 通信世界：按每个 rank 的配置构建一组上下文，共享一把总线锁。
// 线程模型：调用方为每个 rank 起一个线程，线程内模型前向取用对应上下文；总线用
// 条件变量做集合通信 rendezvous。析构时等待所有线程退出。
class CommWorld {
 public:
  // cfgs 长度必须等于 world；每个元素的 rank / world 相互一致。
  explicit CommWorld(const std::vector<ParallelConfig>& cfgs);
  ~CommWorld();

  CommWorld(const CommWorld&) = delete;
  CommWorld& operator=(const CommWorld&) = delete;

  int size() const;
  CommContext& context(int rank) const;
  // 共享所有权版本：供线程本地上下文持有，避免裸引用悬垂。
  std::shared_ptr<CommContext> context_ptr(int rank) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// 线程本地当前通信上下文（非持有）：模型前向通过它取用本 rank 的通信件。
// 通信件生命周期由 CommWorld 持有，线程内只存裸指针，避免跨线程 shared_ptr
// 析构在 MinGW 上的问题；单卡路径保持 nullptr，模型走原生路径。
CommContext* current_comm();
void set_current_comm(CommContext* ctx);

// ---------------------------------------------------------------------------
// 权重切分辅助（供模型构建在加载后按拓扑切分）
// ---------------------------------------------------------------------------

class LinearWeight;
class Tensor;

// 列并行：沿输出维 N 切 world 份，返回本 rank 那份。稠密与 int8-nk 均支持；
// int8 的 scale 随输出行一起切。
LinearWeight shard_column(const LinearWeight& w, int rank, int world);

// 行并行：沿输入维 K 切 world 份，返回本 rank 那份。int8 的 scale 是逐输出行
// 的，与 K 长度无关，因此整份保留、不随 K 切。
LinearWeight shard_row(const LinearWeight& w, int rank, int world);

// 2-D 稠密张量沿行（dim 0）切 world 份。
Tensor slice_rows(const Tensor& t, int rank, int world);

// 2-D 稠密张量沿列（dim 1）切 world 份。
Tensor slice_cols(const Tensor& t, int rank, int world);

}  // namespace coffin
