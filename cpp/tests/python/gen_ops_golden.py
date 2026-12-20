"""生成 ops 算子 golden 数据：torch + reference backend，写 tests/golden/ops_golden.hpp。

Module: coffin/cpp/tests。被 C++ 单测 include；固定随机种子，小尺寸，误差目标
1e-5~1e-4（量化路径按合理容差）。

Constraints:
    * 只生成静态数组与维度常量，不依赖第三方库；torch 用于复算参考数学。
    * 运行：PYTHONPATH=coffin COFFIN_BACKEND=reference python cpp/tests/python/gen_ops_golden.py
"""

from __future__ import annotations

import pathlib

import torch

from backends import ops as bops
from ops.rope import make_rope_tables

torch.manual_seed(0)

# 统一小尺寸：rows=3, cols=16, nh=4, nkv=2, hd=8, rotary_dim=4, slots=4。
R, C = 3, 16
NH, NKV, HD, ROT = 4, 2, 8, 4
SLOTS, N = 4, 3
VOCAB, HIDDEN = 8, 16

# (name, torch dtype, flat values, shape)
ARRAYS: list[tuple[str, torch.dtype, list, tuple[int, ...]]] = []


def add(name: str, tensor: torch.Tensor) -> None:
    ARRAYS.append((name, tensor.dtype, tensor.reshape(-1).tolist(), tuple(tensor.shape)))


def add_raw(name: str, vals: list, dtype: torch.dtype, shape: tuple[int, ...] = ()) -> None:
    ARRAYS.append((name, dtype, list(vals), shape))


# ---- 线性投影（dense / int8-nk） -------------------------------------------

x = torch.randn(R, C)
w = torch.randn(C, C) * 0.5
out = x @ w.t()
add("g_lin_x", x)
add("g_lin_w", w)
add("g_lin_out", out)

wq_src = torch.randn(C, C) * 0.5
amax = wq_src.abs().amax(1).clamp_min(1e-8)
scale = amax / 127.0
q = torch.round(wq_src / scale).clamp(-127, 127).to(torch.int8)
xq = torch.randn(R, C)
w_deq = q.float() * scale[:, None]
out_q = xq @ w_deq.t()
add("g_linq_x", xq)
add("g_linq_q", q)
add("g_linq_s", scale)
add("g_linq_out", out_q)

# ---- RMSNorm / 加门归一化 / silu 乘积 --------------------------------------

gain = 1.0 + torch.randn(C) * 0.2
x = torch.randn(R, C)
out = bops.rms_norm(x, gain, 0, 1e-6)
add("g_norm_x", x)
add("g_norm_gain", gain)
add("g_norm_out", out)

x0 = torch.randn(R, C)
addv = torch.randn(R, C) * 0.3
xa = x0.clone()
out_add = torch.empty_like(xa)
bops.add_rms_norm(xa, addv, gain, out_add, 0, 1e-6)
add("g_add_x0", x0)
add("g_add_add", addv)
add("g_add_gain", gain)
add("g_add_out", out_add)

xg = torch.randn(R, C)
gate_g = torch.randn(R, C)
out_gated = bops.rms_norm_gated(xg, gain, gate_g, 1e-6)
add("g_gated_x", xg)
add("g_gated_gain", gain)
add("g_gated_gate", gate_g)
add("g_gated_out", out_gated)

n_silu = 10
gate_s = torch.randn(n_silu)
up_s = torch.randn(n_silu)
out_silu = bops.silu_mul(gate_s, up_s, torch.empty_like(gate_s))
add("g_silu_gate", gate_s)
add("g_silu_up", up_s)
add("g_silu_out", out_silu)

# ---- RoPE / mRoPE ----------------------------------------------------------

q = torch.randn(R, NH, HD)
k = torch.randn(R, NKV, HD)
cos, sin = make_rope_tables(HD, ROT, 10000.0, R, torch.device("cpu"))
qo = torch.empty_like(q)
ko = torch.empty_like(k)
bops.rope_apply(q, k, cos, sin, qo, ko, ROT)
add("g_rope_q", q)
add("g_rope_k", k)
add("g_rope_cos", cos)
add("g_rope_sin", sin)
add("g_rope_qout", qo)
add("g_rope_kout", ko)

# reference Ops 表没有 mrope 入口；这里按 backend.hpp 的 section 拆分语义复算，
# 与 CpuBackend::mrope_apply 同一套配对公式。
SECTIONS = (1, 1, 0)
half = ROT // 2
cos_m = torch.randn(R, 3, ROT)
sin_m = torch.randn(R, 3, ROT)
qo_m = torch.empty_like(q)
ko_m = torch.empty_like(k)


def mrot(src: torch.Tensor, row_c: torch.Tensor, row_s: torch.Tensor) -> torch.Tensor:
    dst = src.clone()
    lo = 0
    for d in range(3):
        hi = lo + SECTIONS[d]
        c, s = row_c[d], row_s[d]
        for j in range(lo, hi):
            a, b = src[j], src[j + half]
            dst[j] = a * c[j] - b * s[j]
            dst[j + half] = b * c[j] + a * s[j]
        lo = hi
    return dst


for r in range(R):
    for h in range(NH):
        qo_m[r, h] = mrot(q[r, h], cos_m[r], sin_m[r])
    for h in range(NKV):
        ko_m[r, h] = mrot(k[r, h], cos_m[r], sin_m[r])
add("g_mrope_q", q)
add("g_mrope_k", k)
add("g_mrope_cos", cos_m)
add("g_mrope_sin", sin_m)
add("g_mrope_qout", qo_m)
add("g_mrope_kout", ko_m)

# ---- KV 量化 ----------------------------------------------------------------

xkv = torch.randn(R, HD)
qkv = torch.empty(R, HD, dtype=torch.int8)
skv = torch.empty(R)
bops.kv_quant(xkv, qkv, skv)
add("g_kv_x", xkv)
add("g_kv_q", qkv)
add("g_kv_s", skv)

# ---- 分页注意力（GQA + sigmoid gate） --------------------------------------

qa = torch.randn(NH, HD)
gate_a = torch.randn(NH, HD)
kf = torch.randn(SLOTS, NKV, HD)
vf = torch.randn(SLOTS, NKV, HD)
kq = torch.empty(SLOTS, NKV, HD, dtype=torch.int8)
ksc = torch.empty(SLOTS, NKV)
vq = torch.empty(SLOTS, NKV, HD, dtype=torch.int8)
vsc = torch.empty(SLOTS, NKV)
bops.kv_quant(kf, kq, ksc)
bops.kv_quant(vf, vq, vsc)
slots = torch.tensor([0, 2, 3], dtype=torch.int64)
out_attn = torch.empty(NH, HD)
bops.attn_paged(qa, gate_a, kq, vq, ksc, vsc, slots, out_attn,
                torch.tensor(N - 1), SLOTS, NH // NKV, HD ** -0.5)
add("g_attn_q", qa)
add("g_attn_gate", gate_a)
add("g_attn_k", kq)
add("g_attn_v", vq)
add("g_attn_ks", ksc)
add("g_attn_vs", vsc)
add("g_attn_slots", slots)
add("g_attn_out", out_attn)

# ---- 深度因果卷积 + SiLU（单 token / 序列） ---------------------------------

CC, K = 4, 3
cw = torch.randn(CC, K) * 0.3
xc = torch.randn(CC)
st0 = torch.randn(CC, K - 1) * 0.1
st = st0.clone()
out_c = torch.empty(CC)
bops.conv1d_silu(cw, xc, st, out_c)
add("g_conv_w", cw)
add("g_conv_x", xc)
add("g_conv_state0", st0)
add("g_conv_out", out_c)
add("g_conv_state1", st)

T = 3
xs = torch.randn(T, CC)
st0s = torch.randn(CC, K - 1) * 0.1
sts = st0s.clone()
out_cs = bops.conv1d_silu_seq(cw, xs, sts)
add("g_convs_w", cw)
add("g_convs_x", xs)
add("g_convs_state0", st0s)
add("g_convs_out", out_cs)
add("g_convs_state1", sts)

# ---- gated delta 规则 -------------------------------------------------------

NK, NV, DK, DV, REP = 2, 4, 4, 3, 2
qdp = torch.randn(NK, DK)
kdp = torch.randn(NK, DK)
vdp = torch.randn(NV, DV)
bdp = torch.randn(NV)
adp = torch.randn(NV)
negA = -torch.exp(torch.randn(NV))
dtb = torch.randn(NV) * 0.1
qdp_o = torch.empty(NV, DK)
kdp_o = torch.empty(NV, DK)
vdp_o = torch.empty(NV, DV)
beta_o = torch.empty(NV)
g_o = torch.empty(NV)
bops.delta_prologue(qdp, kdp, vdp, bdp, adp, negA, dtb,
                    qdp_o, kdp_o, vdp_o, beta_o, g_o, DK ** -0.5, REP)
add("g_dp_q", qdp)
add("g_dp_k", kdp)
add("g_dp_v", vdp)
add("g_dp_b", bdp)
add("g_dp_a", adp)
add("g_dp_negA", negA)
add("g_dp_dt", dtb)
add("g_dp_qout", qdp_o)
add("g_dp_kout", kdp_o)
add("g_dp_vout", vdp_o)
add("g_dp_beta", beta_o)
add("g_dp_g", g_o)

qds = torch.randn(NV, DK)
kds = torch.randn(NV, DK)
vds = torch.randn(NV, DV)
beta_ds = torch.sigmoid(torch.randn(NV))
g_ds = -torch.rand(NV)
st0 = torch.randn(NV, DK, DV) * 0.05
st_ds = st0.clone()
out_ds = torch.empty(NV, DV)
bops.delta(qds, kds, vds, beta_ds, g_ds, st_ds, out_ds)
add("g_ds_q", qds)
add("g_ds_k", kds)
add("g_ds_v", vds)
add("g_ds_beta", beta_ds)
add("g_ds_g", g_ds)
add("g_ds_state0", st0)
add("g_ds_out", out_ds)
add("g_ds_state1", st_ds)

REC_SLOTS = 2
record = torch.empty(REC_SLOTS, NV, DK + DV + 1)
st_dr = st0.clone()
out_dr = torch.empty(NV, DV)
bops.delta_record(qds, kds, vds, beta_ds, g_ds, st_dr, out_dr, record, 0)
add("g_dr_state0", st0)
add("g_dr_out", out_dr)
add("g_dr_state1", st_dr)
add("g_dr_record", record)

STEPS = 2
base = torch.randn(NV, DK, DV) * 0.05
record_c = torch.empty(STEPS, NV, DK + DV + 1)
for t in range(STEPS):
    record_c[t, :, :DK] = torch.randn(NV, DK) * 0.1
    record_c[t, :, DK:DK + DV] = torch.randn(NV, DV) * 0.1
    record_c[t, :, DK + DV] = torch.exp(-torch.rand(NV))
st_dc = torch.empty(NV, DK, DV)
bops.delta_commit(base, record_c, st_dc, STEPS)
add("g_dc_base", base)
add("g_dc_record", record_c)
add("g_dc_state", st_dc)

# ---- 绑定嵌入（lookup + project） -------------------------------------------

w_emb = torch.randn(VOCAB, HIDDEN) * 0.3
x_emb = torch.randn(HIDDEN)
lookup = w_emb[3]
proj = x_emb @ w_emb.t()
add("g_emb_w", w_emb)
add("g_emb_x", x_emb)
add("g_emb_lookup", lookup)
add("g_emb_proj", proj)

# ---- concat 融合权重（dense 参考） ------------------------------------------

N1, N2 = 6, 10
w1 = torch.randn(N1, HIDDEN) * 0.3
w2 = torch.randn(N2, HIDDEN) * 0.3
xc = torch.randn(HIDDEN)
out_cat = xc @ torch.cat([w1, w2], 0).t()
add("g_cat_w1", w1)
add("g_cat_w2", w2)
add("g_cat_x", xc)
add("g_cat_out", out_cat)

# ---- 写出 hpp --------------------------------------------------------------

DTYPE_TO_CTYPE = {
    torch.float32: "float",
    torch.int8: "int8_t",
    torch.int64: "int64_t",
}

CONSTANTS = {
    "G_ROWS": R,
    "G_COLS": C,
    "G_NH": NH,
    "G_NKV": NKV,
    "G_HD": HD,
    "G_ROT": ROT,
    "G_SLOTS": SLOTS,
    "G_N": N,
    "G_VOCAB": VOCAB,
    "G_HIDDEN": HIDDEN,
    "G_CONV_C": CC,
    "G_CONV_K": K,
    "G_CONV_T": T,
    "G_DP_NK": NK,
    "G_DP_NV": NV,
    "G_DP_DK": DK,
    "G_DP_DV": DV,
    "G_DP_REP": REP,
    "G_REC_SLOTS": REC_SLOTS,
    "G_COMMIT_STEPS": STEPS,
    "G_CAT_N1": N1,
    "G_CAT_N2": N2,
}

out_lines = [
    "// 自动生成，请勿手改；由 tests/python/gen_ops_golden.py 生成。",
    "#pragma once",
    "",
    "#include <cstddef>",
    "#include <cstdint>",
    "",
]
for name, val in CONSTANTS.items():
    out_lines.append(f"constexpr int64_t {name} = {val};")
out_lines.append("")

for name, dtype, vals, shape in ARRAYS:
    ctype = DTYPE_TO_CTYPE[dtype]
    body = ", ".join(str(v) for v in vals)
    out_lines.append(f"static const {ctype} {name}[] = {{ {body} }};")
    out_lines.append(f"constexpr size_t {name}_n = {len(vals)};")
    if shape:
        dims = ", ".join(str(d) for d in shape)
        out_lines.append(f"constexpr int64_t {name}_shape[] = {{ {dims} }};")
    out_lines.append("")

out_path = pathlib.Path(__file__).resolve().parent.parent / "golden" / "ops_golden.hpp"
out_path.write_text("\n".join(out_lines), encoding="utf-8")
print(f"wrote {out_path} ({len(ARRAYS)} arrays)")
