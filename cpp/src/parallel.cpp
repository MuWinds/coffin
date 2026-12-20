// @file parallel.cpp
// @brief 分布式并行配置校验、进程内总线通信件与权重切分实现。
//
// Module: coffin/engine。被模型构建（qwen35 / qwen4exp）与 CLI / server 取用；
// 不依赖任何模型族内部结构。
//
// Constraints:
//   * 总线用互斥锁 + 条件变量做同步 rendezvous；集合通信按调用顺序编号对齐，
//     各 rank 必须进入同一序列的集合通信。
//   * 超时默认 30 秒；任一 rank 报错会向所有等待 rank 传播同一条信息。
//   * 单卡世界（world == 1）通信件退化为本地直拷，不触碰总线。

#include "coffin/parallel.hpp"

#include "coffin/ops.hpp"
#include "coffin/quant.hpp"
#include "coffin/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace coffin {

namespace {

// 集合通信超时：CPU 小模型等价测试不应超过秒级；取 30 秒留足调度余量。
constexpr auto kCommTimeout = std::chrono::seconds(30);

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return fallback;
  try {
    size_t used = 0;
    long parsed = std::stol(v, &used);
    if (used != std::string(v).size()) throw std::invalid_argument("bad int");
    return static_cast<int>(parsed);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string("环境变量 ") + name + " 不是合法整数: " + v);
  }
}

// 单个集合通信的槽位：每个 rank 一份本地载荷，最后到达的 rank 负责归约/拼接。
struct Slot {
  bool posted = false;
  std::vector<float> payload;
};

// 流水线点对点槽位：按 (src, dst) 配对，发送方贴载荷、接收方取走。
struct RelaySlot {
  bool posted = false;
  bool received = false;
  std::vector<float> payload;
};

// 子组集合通信槽位：按组键隔离不同 TP/EP/PP 组的并发归约，互不干扰。
struct GroupSlot {
  std::vector<std::vector<float>> payloads;
  std::vector<float> result;
  int arrived = 0;
  int left = 0;
  bool release = false;
};

// 可复用屏障：一代集合通信内 arrived 计数到达、release 放行；
// 全部 left 离开后重置，进入下一代。各 rank 必须进入同一调用序列。
struct Bus {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<Slot> slots;
  std::vector<float> result;
  int arrived = 0;
  int left = 0;
  bool release = false;
  std::map<std::pair<int, int>, RelaySlot> relays;
  std::map<std::string, GroupSlot> groups;
  bool error = false;
  std::string error_msg;
};

// 单卡本地通信件：所有集合通信都是直拷或空操作。
class LocalCommContext : public CommContext {
 public:
  explicit LocalCommContext(int rank, int world) : rank_(rank), world_(world) {}

  int rank() const override { return rank_; }
  int world_size() const override { return world_; }

  void all_reduce_sum(const std::vector<float>& in,
                      std::vector<float>& out) override {
    out = in;
  }
  void all_gather(const std::vector<float>& in,
                  std::vector<float>& out) override {
    out = in;
  }
  void all_to_all(const std::vector<float>& in, int /*rows*/, int /*width*/,
                  std::vector<float>& out) override {
    out = in;
  }
  void barrier() override {}
  void broadcast(std::vector<float>& /*buf*/, int /*root*/) override {}
  void relay_send(const std::vector<float>& /*payload*/, int /*dst*/) override {}
  void relay_recv(std::vector<float>& /*out*/, int /*src*/) override {}

 private:
  int rank_;
  int world_;
};

// 总线通信件：每个 rank 一个实例，共享同一把 Bus。
class BusCommContext : public CommContext {
 public:
  BusCommContext(std::shared_ptr<Bus> bus, int rank, int world)
      : bus_(std::move(bus)), rank_(rank), world_(world) {}

  int rank() const override { return rank_; }
  int world_size() const override { return world_; }

  void all_reduce_sum(const std::vector<float>& in,
                      std::vector<float>& out) override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    enter(lk);
    bus_->slots[rank_].payload = in;
    bus_->slots[rank_].posted = true;
    ++bus_->arrived;
    if (bus_->arrived == world_) {
      bus_->result.assign(in.size(), 0.0f);
      for (int r = 0; r < world_; ++r) {
        const auto& p = bus_->slots[r].payload;
        for (size_t i = 0; i < p.size(); ++i) bus_->result[i] += p[i];
      }
      bus_->release = true;
      bus_->cv.notify_all();
    } else {
      wait_release(lk);
    }
    out = bus_->result;
    depart(lk);
  }

  void all_gather(const std::vector<float>& in,
                  std::vector<float>& out) override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    enter(lk);
    bus_->slots[rank_].payload = in;
    bus_->slots[rank_].posted = true;
    ++bus_->arrived;
    if (bus_->arrived == world_) {
      size_t total = 0;
      for (int r = 0; r < world_; ++r) total += bus_->slots[r].payload.size();
      bus_->result.resize(total);
      size_t off = 0;
      for (int r = 0; r < world_; ++r) {
        const auto& p = bus_->slots[r].payload;
        std::copy(p.begin(), p.end(), bus_->result.begin() + off);
        off += p.size();
      }
      bus_->release = true;
      bus_->cv.notify_all();
    } else {
      wait_release(lk);
    }
    out = bus_->result;
    depart(lk);
  }

  void all_to_all(const std::vector<float>& in, int rows, int width,
                  std::vector<float>& out) override {
    if (world_ <= 1) {
      out = in;
      return;
    }
    if (rows % world_ != 0) {
      throw std::runtime_error("all_to_all: rows 必须能被 world 整除");
    }
    const int block = rows / world_;
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    enter(lk);
    bus_->slots[rank_].payload = in;
    bus_->slots[rank_].posted = true;
    ++bus_->arrived;
    if (bus_->arrived == world_) {
      bus_->release = true;
      bus_->cv.notify_all();
    } else {
      wait_release(lk);
    }
    // 输出按 rank 不同：本 rank 第 s 块来自源 s 的第 rank_ 块，本地拼回。
    out.assign(static_cast<size_t>(rows) * width, 0.0f);
    for (int s = 0; s < world_; ++s) {
      const auto& p = bus_->slots[s].payload;
      for (int i = 0; i < block; ++i) {
        const size_t src = static_cast<size_t>(rank_) * block + i;
        const size_t dst = static_cast<size_t>(s) * block + i;
        std::copy(p.begin() + src * width, p.begin() + (src + 1) * width,
                  out.begin() + dst * width);
      }
    }
    depart(lk);
  }

  void all_reduce_tp(const std::vector<float>& in, std::vector<float>& out,
                     const ParallelConfig& pc) override {
    if (world_ <= 1 || pc.tp <= 1) {
      out = in;
      return;
    }
    // TP 组：同一 (ep_rank, pp_rank) 下的连续 tp 个 rank。
    const int tpr = pc.tp_rank();
    const int base = rank_ - tpr;
    std::vector<int> members;
    members.reserve(pc.tp);
    for (int i = 0; i < pc.tp; ++i) members.push_back(base + i);
    group_all_reduce(in, out, members, tpr, "tp");
  }

  void all_reduce_ep(const std::vector<float>& in, std::vector<float>& out,
                     const ParallelConfig& pc) override {
    if (world_ <= 1 || pc.ep <= 1) {
      out = in;
      return;
    }
    // EP 组：固定 (tp_rank, pp_rank)，按 step=tp 取 ep 个 rank。
    const int epr = pc.ep_rank();
    const int base = rank_ - epr * pc.tp;
    std::vector<int> members;
    members.reserve(pc.ep);
    for (int e = 0; e < pc.ep; ++e) members.push_back(base + e * pc.tp);
    group_all_reduce(in, out, members, epr, "ep");
  }

  void barrier() override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    enter(lk);
    bus_->slots[rank_].posted = true;
    ++bus_->arrived;
    if (bus_->arrived == world_) {
      bus_->release = true;
      bus_->cv.notify_all();
    } else {
      wait_release(lk);
    }
    depart(lk);
  }

  void broadcast(std::vector<float>& buf, int root) override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    enter(lk);
    bus_->slots[rank_].payload = buf;
    bus_->slots[rank_].posted = true;
    ++bus_->arrived;
    if (bus_->arrived == world_) {
      bus_->result = bus_->slots[root].payload;
      bus_->release = true;
      bus_->cv.notify_all();
    } else {
      wait_release(lk);
    }
    buf = bus_->result;
    depart(lk);
  }

  void relay_send(const std::vector<float>& payload, int dst) override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    auto& slot = bus_->relays[{rank_, dst}];
    slot.payload = payload;
    slot.posted = true;
    bus_->cv.notify_all();
    while (!slot.received && !bus_->error) {
      if (bus_->cv.wait_for(lk, kCommTimeout) == std::cv_status::timeout) {
        signal_error("relay_send 等待对端接收超时（30s）");
        throw std::runtime_error("parallel: relay send timed out");
      }
    }
    throw_if_error(lk);
  }

  void relay_recv(std::vector<float>& out, int src) override {
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    auto& slot = bus_->relays[{src, rank_}];
    while (!slot.posted && !bus_->error) {
      if (bus_->cv.wait_for(lk, kCommTimeout) == std::cv_status::timeout) {
        signal_error("relay_recv 等待对端发送超时（30s）");
        throw std::runtime_error("parallel: relay recv timed out");
      }
    }
    throw_if_error(lk);
    out = slot.payload;
    slot.received = true;
    bus_->cv.notify_all();
  }

 private:
  std::shared_ptr<Bus> bus_;
  int rank_;
  int world_;

  // 子组全归约：members 为按组内顺序排列的全局 rank；local 是本 rank 的组内序号。
  void group_all_reduce(const std::vector<float>& in, std::vector<float>& out,
                        const std::vector<int>& members, int local,
                        const char* label) {
    const int G = static_cast<int>(members.size());
    if (G <= 1) {
      out = in;
      return;
    }
    const int stride = members[1] - members[0];
    const std::string key = std::string(label) + ":" +
                            std::to_string(members.front()) + ":" +
                            std::to_string(G) + ":" + std::to_string(stride);
    std::unique_lock<std::mutex> lk(bus_->mu);
    throw_if_error(lk);
    auto& g = bus_->groups[key];
    if (static_cast<int>(g.payloads.size()) != G) g.payloads.resize(G);
    // 等上一代所有组员取走结果并重置后再进入下一代。
    while (g.left != 0 && !bus_->error) {
      if (bus_->cv.wait_for(lk, kCommTimeout) == std::cv_status::timeout) {
        signal_error("子组集合通信等待上一代结束超时（30s）");
        throw std::runtime_error("parallel: group collective timed out");
      }
    }
    throw_if_error(lk);

    g.payloads[local] = in;
    ++g.arrived;
    if (g.arrived == G) {
      g.result.assign(in.size(), 0.0f);
      for (int r = 0; r < G; ++r) {
        const auto& p = g.payloads[r];
        for (size_t i = 0; i < p.size(); ++i) g.result[i] += p[i];
      }
      g.release = true;
      bus_->cv.notify_all();
    } else {
      while (!g.release && !bus_->error) {
        if (bus_->cv.wait_for(lk, kCommTimeout) == std::cv_status::timeout) {
          signal_error("子组集合通信等待对等 rank 超时（30s）");
          throw std::runtime_error("parallel: group collective timed out");
        }
      }
      throw_if_error(lk);
    }
    out = g.result;
    ++g.left;
    if (g.left == G) {
      for (auto& p : g.payloads) p.clear();
      g.result.clear();
      g.arrived = 0;
      g.left = 0;
      g.release = false;
      bus_->cv.notify_all();
    }
  }

  // 进入当前一代：等上一代所有 rank 离开（depart 已重置计数）后再计数。
  void enter(std::unique_lock<std::mutex>& lk) {
    while (bus_->left != 0) bus_->cv.wait(lk);
    if (bus_->slots.empty()) bus_->slots.resize(world_);
  }

  void wait_release(std::unique_lock<std::mutex>& lk) {
    while (!bus_->release && !bus_->error) {
      if (bus_->cv.wait_for(lk, kCommTimeout) == std::cv_status::timeout) {
        signal_error("集合通信等待超时（30s）：对等 rank 未到达");
        throw std::runtime_error("parallel: collective timed out");
      }
    }
    throw_if_error(lk);
  }

  void throw_if_error(std::unique_lock<std::mutex>& lk) {
    (void)lk;
    if (bus_->error) throw std::runtime_error(bus_->error_msg);
  }

  void depart(std::unique_lock<std::mutex>& lk) {
    (void)lk;
    ++bus_->left;
    if (bus_->left == world_) {
      // 整代取走：清空槽位并重置计数，唤醒可能在 enter 等待的 rank。
      for (auto& s : bus_->slots) {
        s.posted = false;
        s.payload.clear();
      }
      bus_->result.clear();
      bus_->arrived = 0;
      bus_->left = 0;
      bus_->release = false;
      bus_->cv.notify_all();
    }
  }

  // 调用方必须已持有 bus_->mu。
  void signal_error(const std::string& msg) {
    if (!bus_->error) {
      bus_->error = true;
      bus_->error_msg = msg;
    }
    bus_->cv.notify_all();
  }
};

// 线程本地裸指针（非持有）；通信件生命周期由 CommWorld 管理。
thread_local CommContext* g_current_comm = nullptr;

}  // namespace

// 默认退化：纯 TP / 纯 EP 的全局上下文本身就是一个通信组。
void CommContext::all_reduce_tp(const std::vector<float>& in,
                                std::vector<float>& out,
                                const ParallelConfig& /*pc*/) {
  all_reduce_sum(in, out);
}

void CommContext::all_reduce_ep(const std::vector<float>& in,
                                std::vector<float>& out,
                                const ParallelConfig& /*pc*/) {
  all_reduce_sum(in, out);
}

void CommContext::relay_send(const std::vector<float>& /*payload*/, int /*dst*/) {
  throw std::runtime_error("parallel: 当前通信件不支持 relay_send");
}

void CommContext::relay_recv(std::vector<float>& /*out*/, int /*src*/) {
  throw std::runtime_error("parallel: 当前通信件不支持 relay_recv");
}

// ---------------------------------------------------------------------------
// ParallelConfig
// ---------------------------------------------------------------------------

const char* ParallelConfig::mode() const {
  if (world <= 1) return "single";
  if (pp > 1) return "pp";
  if (ep > 1) return "ep";
  return "tp";
}

bool ParallelConfig::valid(std::string* err) const {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  if (tp < 1 || ep < 1 || pp < 1 || world < 1) {
    return fail("tp / ep / pp / world 都必须 >= 1");
  }
  if (rank < 0 || rank >= world) {
    return fail("rank 必须落在 [0, world) 区间内");
  }
  if (world != tp * ep * pp) {
    return fail("world 必须等于 tp * ep * pp（当前 world=" + std::to_string(world) +
                "，tp*ep*pp=" + std::to_string(tp * ep * pp) + "）");
  }
  return true;
}

void ParallelConfig::validate() const {
  std::string err;
  if (!valid(&err)) throw std::runtime_error("并行配置非法: " + err);
}

ParallelConfig parallel_config_from_env(ParallelConfig cfg) {
  cfg.tp = env_int("COFFIN_TP", cfg.tp);
  cfg.ep = env_int("COFFIN_EP", cfg.ep);
  cfg.pp = env_int("COFFIN_PP", cfg.pp);
  cfg.rank = env_int("COFFIN_RANK", cfg.rank);
  cfg.world = env_int("COFFIN_WORLD", cfg.world);
  cfg.validate();
  return cfg;
}

// ---------------------------------------------------------------------------
// CommWorld
// ---------------------------------------------------------------------------

struct CommWorld::Impl {
  std::shared_ptr<Bus> bus;
  std::vector<std::shared_ptr<CommContext>> contexts;
};

CommWorld::CommWorld(const std::vector<ParallelConfig>& cfgs) : impl_(std::make_unique<Impl>()) {
  if (cfgs.empty()) throw std::runtime_error("CommWorld: 至少需要一个 rank 配置");
  const int world = static_cast<int>(cfgs.size());
  for (int i = 0; i < world; ++i) {
    cfgs[i].validate();
    if (cfgs[i].world != world || cfgs[i].rank != i) {
      throw std::runtime_error("CommWorld: 第 " + std::to_string(i) +
                              " 个配置的 rank/world 与世界大小不一致");
    }
  }
  impl_->bus = std::make_shared<Bus>();
  impl_->contexts.reserve(world);
  for (int r = 0; r < world; ++r) {
    if (world == 1) {
      impl_->contexts.push_back(std::make_shared<LocalCommContext>(r, 1));
    } else {
      impl_->contexts.push_back(
          std::make_shared<BusCommContext>(impl_->bus, r, world));
    }
  }
}

CommWorld::~CommWorld() = default;

int CommWorld::size() const { return static_cast<int>(impl_->contexts.size()); }

CommContext& CommWorld::context(int rank) const {
  if (rank < 0 || rank >= size()) throw std::out_of_range("CommWorld::context: rank 越界");
  return *impl_->contexts[rank];
}

std::shared_ptr<CommContext> CommWorld::context_ptr(int rank) const {
  if (rank < 0 || rank >= size()) throw std::out_of_range("CommWorld::context_ptr: rank 越界");
  return impl_->contexts[rank];
}

// ---------------------------------------------------------------------------
// 线程本地上下文
// ---------------------------------------------------------------------------

CommContext* current_comm() { return g_current_comm; }

void set_current_comm(CommContext* ctx) { g_current_comm = ctx; }

// ---------------------------------------------------------------------------
// 权重切分
// ---------------------------------------------------------------------------

namespace {

// 稠密 f32 张量沿行（dim 0）切出 rank 那段。
Tensor dense_slice_rows(const Tensor& t, int rank, int world) {
  if (t.dim() != 2) throw std::invalid_argument("shard: 期望 2-D 张量");
  const int64_t n = t.shape()[0];
  const int64_t k = t.shape()[1];
  if (n % world != 0) {
    throw std::runtime_error("shard: 输出维 " + std::to_string(n) + " 不能被 world=" +
                             std::to_string(world) + " 整除");
  }
  const int64_t rows = n / world;
  Tensor out({rows, k}, DType::F32);
  const float* src = t.f32();
  float* dst = out.f32();
  std::copy(src + static_cast<size_t>(rank) * rows * k,
            src + static_cast<size_t>(rank + 1) * rows * k, dst);
  return out;
}

// 稠密 f32 张量沿列（dim 1）切出 rank 那段。
Tensor dense_slice_cols(const Tensor& t, int rank, int world) {
  if (t.dim() != 2) throw std::invalid_argument("shard: 期望 2-D 张量");
  const int64_t n = t.shape()[0];
  const int64_t k = t.shape()[1];
  if (k % world != 0) {
    throw std::runtime_error("shard: 输入维 " + std::to_string(k) + " 不能被 world=" +
                             std::to_string(world) + " 整除");
  }
  const int64_t cols = k / world;
  Tensor out({n, cols}, DType::F32);
  const float* src = t.f32();
  float* dst = out.f32();
  for (int64_t r = 0; r < n; ++r) {
    std::copy(src + r * k + static_cast<size_t>(rank) * cols,
              src + r * k + static_cast<size_t>(rank + 1) * cols, dst + r * cols);
  }
  return out;
}

}  // namespace

Tensor slice_rows(const Tensor& t, int rank, int world) {
  return dense_slice_rows(t, rank, world);
}

Tensor slice_cols(const Tensor& t, int rank, int world) {
  return dense_slice_cols(t, rank, world);
}

LinearWeight shard_column(const LinearWeight& w, int rank, int world) {
  if (world <= 1) return w;
  if (!w.quantized) {
    return LinearWeight::from_dense(dense_slice_rows(w.dense, rank, world));
  }
  // int8-nk：scale 逐输出行，随 N 一起切。
  const int64_t n = w.q.n;
  const int64_t k = w.q.k;
  if (n % world != 0) {
    throw std::runtime_error("shard_column: 输出维 " + std::to_string(n) +
                             " 不能被 world=" + std::to_string(world) + " 整除");
  }
  const int64_t rows = n / world;
  Tensor wq({rows, k}, DType::I8);
  std::vector<float> scale(static_cast<size_t>(rows));
  const int8_t* src = w.q.wq.i8();
  int8_t* dst = wq.i8();
  std::copy(src + static_cast<size_t>(rank) * rows * k,
            src + static_cast<size_t>(rank + 1) * rows * k, dst);
  std::copy(w.q.scale.begin() + static_cast<size_t>(rank) * rows,
            w.q.scale.begin() + static_cast<size_t>(rank + 1) * rows, scale.begin());
  return LinearWeight::from_quant(QWeight(std::move(wq), std::move(scale)));
}

LinearWeight shard_row(const LinearWeight& w, int rank, int world) {
  if (world <= 1) return w;
  if (!w.quantized) {
    return LinearWeight::from_dense(dense_slice_cols(w.dense, rank, world));
  }
  // 行并行沿 K 切；scale 是逐输出行的，与 K 无关，整份保留。
  const int64_t n = w.q.n;
  const int64_t k = w.q.k;
  if (k % world != 0) {
    throw std::runtime_error("shard_row: 输入维 " + std::to_string(k) +
                             " 不能被 world=" + std::to_string(world) + " 整除");
  }
  const int64_t cols = k / world;
  Tensor wq({n, cols}, DType::I8);
  const int8_t* src = w.q.wq.i8();
  int8_t* dst = wq.i8();
  for (int64_t r = 0; r < n; ++r) {
    std::copy(src + r * k + static_cast<size_t>(rank) * cols,
              src + r * k + static_cast<size_t>(rank + 1) * cols, dst + r * cols);
  }
  return LinearWeight::from_quant(QWeight(std::move(wq), w.q.scale));
}

}  // namespace coffin
