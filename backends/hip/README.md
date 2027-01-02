# coffin.cpp HIP backend

AMD ROCm/HIP 后端的 kernel 与 host 包装层。数值口径与 `backends/cpu/backend_cpu.cpp`
（CPU 参考后端）逐行对齐：fp32 累加、逐行 int8-nk 权重 scale、kv_quant 就近偶数
舍入、分页注意力在 softmax 加权 V 之后逐元素乘 `sigmoid(gate)`、delta 各步按
CPU 语义递推。

## 目录与职责

| 文件 | 职责 |
|---|---|
| `hip_ops.h` | 纯 C++17 的 launcher 声明，不含任何 HIP 头；host 指针由 `backends/hip/backend_hip.cpp` 负责分配/拷贝 |
| `hip_ops.hip` | `__global__` 内核 + 启动器；由 hipcc 编译，只依赖 HIP SDK 运行时 |
| `backend_hip.cpp`（本目录） | `HipBackend : Backend`；RAII device 缓冲、拷入/拷出；`create_hip_backend` 工厂 |

## 构建

默认 **OFF**，不影响默认 g++/MSVC 构建：

```bash
# 默认 CPU-only
cmake -S . -B build
cmake --build build

# 打开 HIP
cmake -S . -B build -DCOFFIN_ENABLE_HIP=ON \
      -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build
```

相关环境变量 / CMake 变量：

- `ROCM_PATH` / `HIP_PATH`：ROCm 安装前缀（非标准路径时显式设置）。
- `COFFIN_ENABLE_HIP`（`cmake/hip.cmake` 内 `option`，默认 `OFF`）。
- 定义 `COFFIN_HAVE_HIP=1` 后，`backends/hip/backend_hip.cpp` 才会包含 HIP 头并实例化
  `HipBackend`；未定义时工厂返回 `nullptr` 并给出可操作诊断。

## 内核实现映射

| Backend 方法 | kernel | 并行粒度 |
|---|---|---|
| `linear`（dense F32） | `k_linear_dense` | 每输出元素一线程，归约 K |
| `linear`（int8-nk） | `k_linear_i8` | 每输出元素一线程，归约 K，结果乘逐行 scale |
| `rms_norm` | `k_rms_norm` | 每行一线程 |
| `add_rms_norm` | `k_add_rms_norm` | 每行一线程；x 就地累加回写 |
| `rms_norm_gated` | `k_rms_norm_gated` | 每行一线程；`silu(gate)` 乘在归一化后 |
| `silu_mul` | `k_silu_mul` | 每元素一线程 |
| `rope_apply` | `k_rope` | 每 (row, head) 一线程；尾部非旋转通道原样拷过 |
| `mrope_apply` | `k_mrope` | 每 (row, head) 一线程；sections 拆三段频率 |
| `kv_quant` | `k_kv_quant` | 每行一线程；`scale=max(|row|)/127`，下限 1e-5 |
| `attn_paged` | `k_attn_paged` | 每头一 block；共享内存存 n 槽分数 + denom；gate 在加权 V 后逐元素乘 |
| `attn_prefill` | `k_attn_prefill` | 每 (query 行, 头) 一 block；因果前缀 0..t，共享内存存 q_rows 槽分数 + denom |
| `conv1d_silu` | `k_conv1d_silu` | 每通道一线程；状态左移并追加 x |
| `conv1d_silu_seq` | `k_conv_seq_out` + `k_conv_seq_state` | 每 (t,c) 一线程出窗；第二 kernel 跨块更新状态 |
| `delta_prologue` | `k_delta_prologue` | 每 value 头一线程；q/k L2 归一化，beta/g 建缓冲 |
| `delta_step` | `k_delta_step` | 每头一线程；状态就地衰减、秩一更新、出算 |
| `delta_step_record` | `k_delta_record` | 同 step，额外写 record：k、更新向量 d、alpha |
| `delta_commit` | `k_delta_commit` | 每头一线程；从 base 串行重放 recorded 更新 |

## 已验证 / 未验证状态

**本机（Windows，无 HIP SDK）：**

- `backend_hip.cpp` 在 **未定义** `COFFIN_HAVE_HIP` 的情况下通过 g++ 语法检查
  （不含任何 HIP 头）；工厂返回 nullptr。定义 `COFFIN_HAVE_HIP` 后，用桩
  `hip_runtime.h` 做了主机侧 `-fsyntax-only` 解析检查。
- 默认 g++/CMake 构建不受 HIP 片段影响。

**尚未验证（需要 HIP 工具链 + GPU）：**

- `hip_ops.hip` 未用 hipcc 编译过；kernel 语法为人工核对，未跑设备。
- 未与 CPU 后端 / golden 数据做数值对拍；`attn_prefill`、权重驻留缓存待真机验证。

## 后续验证步骤

1. 安装 ROCm/HIP SDK，确认 `hipcc` 在 PATH，`hipGetDeviceCount` 返回 >0。
2. `-DCOFFIN_ENABLE_HIP=ON` 配置并构建；修掉编译器报的内核语法/类型问题。
3. 跑 `tests/test_ops.cpp`（golden 见 `tests/golden/ops_golden.hpp`），用
   `select_backend("hip")` 切到 HIP 后端；容差口径与 CPU 用例一致：
   dense/norm/rope/conv/delta 1e-5~1e-4，int8 权重与 KV/attn 3e-2。
4. 必要时按 shape 再优化：行归约改共享内存分块、注意力多头并行、delta 状态
   常驻 device 而非每步拷入拷出。

## 已知风险 / 限制

- **权重驻留缓存（已落地）**：同一 LinearWeight 按 host 标识缓存设备缓冲，
  只上传一次；激活 x/y 缓冲复用。K/V 池与状态张量仍按算子上传，池常驻为后续优化。
- **注意力紧凑拷贝**：接口未传池总槽位数，host 层只上传 `slots[]` 引用到的行，
  kernel 按紧凑行号寻址；重复引用同一槽位时上传重复行（小 n 下可接受）。
- **舍入一致性**：`kv_quant` 用设备 `rintf`（就近偶数）对齐 CPU `std::nearbyintf`；
  若目标 HIP 设备数学库行为不同，需在对拍时复核。
- **指数/对数精度**：内核用标准设备 `expf`/`log1pf`/`sqrtf`，未用 fast-math 内建；
  与 CPU fp32 的偏差预期在 1e-6 量级。
- **未覆盖算子**：`attn_paged_batch`、MoE grouped/dispatch/gather、hyper 系列、
  QSA 稀疏注意力、投机 multi-q、triangular solve 不在本后端范围。
