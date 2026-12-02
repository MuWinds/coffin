"""The pure-torch backend: the reference implementation of every op, and the spec the kernels are checked against.

This backend is the safety net that makes the platform abstraction total. Every
op in :class:`~coffin.backends.protocol.Ops` has a plain-torch implementation
here, so a platform with no native kernel still runs the model -- slower, but
with no `if backend.available()` fork anywhere in the model code. New platforms
are required to match these numbers before they are tuned for speed, so this
file is the specification, not a fallback of last resort.

The maths is lifted from the eager branches that are currently spread over
``models/qwen35/{full_attn,linear_attn}.py``, ``ops/gemv.py`` and
``ops/norm.py``. Moving them here is what lets those branches be deleted.

Module: ``coffin/backends/reference``. Leaf of the backend subtree: it imports
``coffin.backends.protocol``, ``torch`` and the leaf module ``int8_weights``, and
nothing else from ``coffin``. ``backends/{hip,intel}`` import :func:`fill` to
complete their own tables, so this module must never import them back.

Constraints:
    * Device-agnostic by construction: no ``"cuda"``, no device literal, no
      allocation outside the caller's ``out`` buffers. Reference ops run on
      whatever device their inputs are on, which is what makes a CPU-only smoke
      test (`COFFIN_BACKEND=reference`) possible.
    * Numbers are not bit-identical to the kernels and must not be forced to be:
      the reference accumulates in fp32 where a kernel may stay in the activation
      dtype (e.g. attention dequantises the int8 KV in fp32 before the matmul).
      Conformance compares against the reference with a tolerance table, so being
      the *more* accurate side is the point.
    * Buffers named ``out``/``conv_state``/``*_out`` are caller-owned and written
      with ``copy_``. Replacing them would break the graph-capture contract of
      the surrounding model code, which holds their addresses fixed.
    * The int8 KV cache, ``QWeight`` weights and the fp32 recurrent state are
      model-side storage formats; the reference must accept them as they come
      rather than re-quantising, or a reference run would not be the same model.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from backends.protocol import Caps, Ops, make_device
from int8_weights import QWeight

#: Mask fill value; ``-inf`` makes the softmax weight exactly zero.
NEG_INF = float("-inf")

#: Backend identifier, i.e. what ``COFFIN_BACKEND`` accepts.
NAME = "reference"


# Activation dtype of the model's compute path. The reference runs in bf16
# because that is what the model allocates and what the int8 KV quantiser is
# written against; on a CPU-only host this is slow but correct, and correctness on
# a host with no accelerator is the whole reason this backend exists.
_CAPS = Caps(
    name=NAME,
    device="cpu",
    device_name="torch-eager",
    native=frozenset(),
    act_dtype=torch.bfloat16,
    weight_dtype=torch.bfloat16,
    graph=False,
    autotune=False,
    attn_split=1,
    batch_attn=True,
    int8_weights=False,
    recurrent_state=True,
)


def _linear(w: torch.Tensor | QWeight, x: torch.Tensor,
            weight_dtype: torch.dtype) -> torch.Tensor:
    """Project activations with a row-major weight, for any row count.

    Args:
        w: ``[N, K]`` row-major weight, plain tensor or ``QWeight``.
        x: Activations, ``[K]`` or ``[C, K]``.
        weight_dtype: Dtype an int8 weight dequantises to when the activations are
            no wider: on this backend that is the caps ``weight_dtype``.

    Returns:
        ``[N]`` or ``[C, N]`` in ``x``'s dtype. The computation runs in the wider
        of the two operands, so an int8 weight dequantises straight into fp32
        when the caller is in fp32 (no bf16 round trip), while a bf16 model call
        stays in bf16 exactly like the kernel. One GEMM covers the single-row and
        the prefill regimes: the reference has no kernel choice to make, which is
        the distinction the three ``linear*`` names hide from the caller.
    """
    compute = torch.promote_types(x.dtype, weight_dtype)
    if isinstance(w, QWeight) and x.ndim <= 2:
        # 壳下 ``F`` 是 ``cxrt.ttnn.functional``，那里有一个把 int8 权重留在 int8、
        # 标尺折进 GEMM 的入口（W8A16）。真 torch 没有这个函数，于是落回下面的
        # 反量化 + ``F.linear``——本文件只依赖 torch，不为加速去 import 内核层。
        fused = getattr(F, "linear_qweight", None)
        if fused is not None:
            return fused(x, w)
    dense = w.dequant(compute) if isinstance(w, QWeight) else w.to(compute)
    return F.linear(x.to(compute), dense).to(x.dtype)


def _moe_gather_sum(hid: torch.Tensor, slot_pos: torch.Tensor,
                    weights: torch.Tensor, tokens: int, top_k: int,
                    out: torch.Tensor | None = None) -> torch.Tensor:
    """按槽位收集专家输出、乘路由权重并沿 top_k 累加，参考实现。"""
    hidden = int(hid.shape[-1])
    if out is None:
        out = torch.empty((tokens, hidden), dtype=hid.dtype, device=hid.device)
    sp = slot_pos.reshape(tokens, top_k).long()
    valid = sp >= 0
    safe = sp.clamp_min(0)
    gathered = hid.index_select(0, safe.reshape(-1)).view(tokens, top_k, hidden).float()
    w = weights.reshape(tokens, top_k).float() * valid.float()
    out.copy_((gathered * w[:, :, None]).sum(dim=1).to(out.dtype))
    return out


def _moe_grouped_merge(w, x: torch.Tensor, offsets: torch.Tensor,
                       rw: torch.Tensor, *, weight_dtype) -> torch.Tensor:
    """参考语义下的归并形态：分组投影后按行权重加权求和。

    参考路径不做激活量化，所以它的输出是「无激活量化」的上界。
    """
    out = _moe_grouped(w, x, offsets, weight_dtype=weight_dtype)
    return (out.float() * rw.reshape(-1, 1).float()).sum(0, keepdim=True).to(out.dtype)


def _moe_grouped(w, x: torch.Tensor, offsets: torch.Tensor,
                 weight_dtype: torch.dtype) -> torch.Tensor:
    """把按专家排好序的激活逐专家投影，作为 ``moe_grouped`` 的正确性基线。

    这里的写法是**参考语义**，不是实现：每个专家单独做一次 ``F.linear``，范围由
    ``offsets`` 给出。它慢（E 次小 GEMM），但每一步都直接对应公式，所以任何内核
    版本都能拿它当 oracle。

    空专家要跳过：``offsets[e] == offsets[e+1]`` 时对 ``[0, K]`` 做矩阵乘，
    多数后端能算但会白付一次启动，而 decode 期 128 个专家里往往只有几个非空。

    Args:
        w: 专家栈，``[E, N, K]``，:class:`int8_weights.QWeightMoE` 或稠密张量。
        x: 激活，``[tokens, K]``，已按专家号排序。
        offsets: ``[E+1]`` 前缀和，第 ``e`` 个专家吃 ``x[offsets[e]:offsets[e+1]]``。
        weight_dtype: int8 权重要反量化到的 dtype（权重比激活宽时不反量化）。

    Returns:
        ``[tokens, N]``，dtype 同 ``x``。
    """
    experts = len(offsets) - 1
    limit = int(offsets[-1])
    out = torch.empty((limit, w.n), dtype=x.dtype, device=x.device)
    bounds = offsets.tolist()
    for index in range(experts):
        begin, end = bounds[index], bounds[index + 1]
        if begin == end:
            continue
        dense = (w.expert(index) if hasattr(w, "expert") else w[index])
        compute = torch.promote_types(x.dtype, weight_dtype)
        body = (dense.dequant(compute) if isinstance(dense, QWeight)
                else dense.to(compute))
        out[begin:end] = F.linear(x[begin:end].to(compute), body).to(x.dtype)
    return out


def _moe_router(logits: torch.Tensor, top_k: int, normalize: bool
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """把路由写成 ``softmax -> topk -> 归一化``，作为 ``moe_router`` 的正确性基线。

    这就是 ``models/qwen4exp/moe.py`` 里 ``TopKRouter`` 原本的写法，一字不改：fp32
    softmax（``dtype=torch.float`` 让上游先窄化再算）、对概率取 ``topk``、按
    ``norm_topk_prob`` 决定要不要再除以 top-k 自己的和。任何后端内核版的路由都拿它当
    oracle，所以它必须保持「慢但对」——不要在这里做任何融合。

    Args:
        logits: ``[tokens, num_experts]``，dtype 是激活 dtype。
        top_k: 每 token 取的专家数。
        normalize: 是否把 top-k 概率再归一化（``norm_topk_prob``）。

    Returns:
        ``(index, weight)``：前者 ``[tokens, top_k]`` int64 按概率降序，后者同形、
        dtype 同 ``logits``。
    """
    probs = torch.softmax(logits, dtype=torch.float, dim=-1)
    value, index = torch.topk(probs, top_k, dim=-1)
    if normalize:
        value = value / value.sum(dim=-1, keepdim=True)
    return index, value.to(logits.dtype)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, stride: int = 0,
              eps: float = 1e-6) -> torch.Tensor:
    """Zero-centred RMSNorm over the last axis of a 2-D activation block.

    Written out by hand instead of calling ``F.rms_norm``: that entry point is
    torch 2.4+, and the CoreX deployment on this cluster runs torch 2.1, where the
    attribute does not exist and every reference call raises. The arithmetic is
    the same one the fused kernels implement -- an fp32 mean square, an fp32
    rsqrt, then the gain multiply in the activation dtype.

    Args:
        x: Rows to normalise, ``[M, N]``, at any row pitch.
        w: Gain, ``[N]``, already carrying the checkpoint's ``1 + w`` offset.
        stride: Element pitch between rows. Unused here: the row-major read of
            ``x`` already gives the pitch. It stays in the signature so the
            contract matches a native kernel that needs it for column slices.
        eps: Variance floor; the checkpoint's ``layer_norm_eps``.

    Returns:
        The normalised block, same shape and dtype as ``x``.
    """
    del stride
    xf = x.to(torch.float32)
    scale = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * scale).to(x.dtype) * w.to(x.dtype)


def _moe_decode_block(*args, **kwargs):
    """参考后端不提供 MoE 块的合成入口。

    Raises:
        RuntimeError: 总是抛出。这一项只是把核心后端已有的十来个算子合成一次调用，
            参考路径逐算子调用本身就是它的语义，没有需要模拟的东西。
    """
    raise RuntimeError(
        "moe_decode_block is a corex-only fused entry; call the individual ops instead.")


def _rms_norm_gated(x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor,
                    eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm scaled by ``silu(gate)``, normalised per head.

    Args:
        x: Activations, ``[..., dv]``; the last axis is the per-head width.
        w: Per-head gain, ``[dv]``. It is not the flattened width: normalising
            across the flattened width would divide by the RMS of every head.
        gate: Gate tensor shaped like ``x``; silu is applied here.
        eps: Variance floor.

    Returns:
        Same shape and dtype as ``x``.
    """
    return _rms_norm(x, w, 0, eps) * F.silu(gate)


def _add_rms_norm(x: torch.Tensor, add: torch.Tensor, w: torch.Tensor,
                  out: torch.Tensor, stride: int = 0,
                  eps: float = 1e-6) -> torch.Tensor:
    """Residual add into ``x``, then the zero-centred RMSNorm of the sum into ``out``.

    The upstream spelling is ``x = x + add`` followed by a norm of ``x``: two
    launches and two reads of the residual. This is the same arithmetic with the
    sum materialised once, which is what a fused kernel does, so the reference and
    the kernel agree by construction rather than by tolerance.

    Args:
        x: Residual stream, ``[M, N]``; accumulated in place.
        add: Mixer output to add, same shape as ``x``.
        w: Gain, ``[N]``, carrying the ``1 + w`` offset.
        out: Normalised result, ``[M, N]``, written in place. Must not alias ``x``:
            the residual has to survive the norm.
        stride: Element pitch of ``x`` between rows. Unused here for the same
            reason as in :func:`_rms_norm`.
        eps: Variance floor.

    Returns:
        ``out``, for call chaining.
    """
    del stride
    x.add_(add)
    out.copy_(_rms_norm(x, w, 0, eps))
    return out


def _silu_mul(gate: torch.Tensor, up: torch.Tensor,
              out: torch.Tensor) -> torch.Tensor:
    """``out = silu(gate) * up``, the SwiGLU product, into a caller-owned buffer.

    Args:
        gate: Gate half of the fused projection, ``[...]``.
        up: Up half, same shape as ``gate``.
        out: Destination, same shape. May alias ``up``: the product overwrites it
            and nothing reads ``up`` afterwards.

    Returns:
        ``out``, for call chaining.
    """
    out.copy_(F.silu(gate) * up)
    return out


def _kv_store(k: torch.Tensor, v: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
              slot: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
              ksc: torch.Tensor, vsc: torch.Tensor) -> torch.Tensor:
    """单 token 的 k/v 与标尺写进线性 KV 缓存的 ``slot`` 列，作为融合入口的基线。

    corex 这个入口是一次 ``kv_store`` 内核（四次写合成一次发射）。参考路径不需要
    省发射，但**需要入口存在**：``models/qwen35/full_attn.py`` 在单槽位形状上
    无条件调它，没有这条就退不到 ``index_copy_`` 的四行写法。语义与那四行逐字相同。

    Args:
        k: ``[nkv, hd]`` int8 key 行。
        v: 同形状的 value 行。
        ks: ``[nkv]`` fp32 key 标尺。
        vs: 同形状的 value 标尺。
        slot: ``[1]`` 槽位号。
        kc: k 缓存，``[nkv, slots, hd]``，原地写入。
        vc: v 缓存。
        ksc: key 标尺缓存，``[nkv, slots]``。
        vsc: value 标尺缓存。

    Returns:
        ``kc``，便于调用链串接。
    """
    s = int(slot.reshape(-1)[0])
    kc[:, s] = k
    vc[:, s] = v
    ksc[:, s] = ks
    vsc[:, s] = vs
    return kc


def _kv_pool_store(k: torch.Tensor, v: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
                   slot: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
                   ksc: torch.Tensor, vsc: torch.Tensor, layer: int,
                   head_major: bool) -> bool:
    """把一层的一个 token 写进 paged 池的 ``[layer, slot]`` 单元。

    池是 ``[layers, slots, nkv, hd]``；``head_major`` 时是 ``[layers, nkv, slots, hd]``，
    scale 少最后一维、单元号相同。单槽位是这条路的前提——多槽位（预填充的行表）由调用方
    自己走逐张量写回，这里返回 ``False`` 让它回退。

    Args:
        k: ``[nkv, hd]`` int8 key 行。
        v: 同形状的 value 行。
        ks: ``[nkv]`` fp32 key scale。
        vs: 同形状的 value scale。
        slot: ``[1]`` 槽位号。
        kc: k 池，原地写入。
        vc: v 池。
        ksc: key scale 池。
        vsc: value scale 池。
        layer: 全注意力层在池层轴上的下标。
        head_major: 池是否按 ``[layers, nkv, slots, hd]`` 排。

    Returns:
        是否写成功。
    """
    if slot.numel() != 1:
        return False
    s = int(slot.reshape(-1)[0])
    lay = int(layer)
    if head_major:
        kc[lay, :, s] = k
        vc[lay, :, s] = v
        ksc[lay, :, s] = ks
        vsc[lay, :, s] = vs
    else:
        kc[lay, s] = k
        vc[lay, s] = v
        ksc[lay, s] = ks
        vsc[lay, s] = vs
    return True


def _shared_gate_scale(x: torch.Tensor, w: torch.Tensor, src: torch.Tensor,
                       out: torch.Tensor) -> torch.Tensor:
    """``out = src * sigmoid(x · w)``，共享专家的门标量。

    这个算子存在的理由就是把参考链的六次启动收成一次：``x.float()``、``mul``、
    ``sum``、``to``、``sigmoid``、``mul`` 作用在一个 2048 维向量上，算出来的只是
    一个标量，代价几乎全是启动下限。

    Args:
        x: 激活，``[rows, width]`` 或 ``[width]``。
        w: fp32 门权重，``[width]``。
        src: 被缩放的输入，形状同 ``x``。
        out: 目的地，形状同 ``x``，允许与 ``src`` 重叠。

    Returns:
        ``out``，便于调用链串接。
    """
    scalar = (x.float() * w).sum(-1, keepdim=True).to(x.dtype)
    out.copy_(src * torch.sigmoid(scalar))
    return out


def _rope_apply(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
                rotary_dim: int) -> torch.Tensor:
    """Rotate the leading ``rotary_dim`` channels of every q/k head into caller buffers.

    ``rotate_half`` pairs channel ``i`` with ``i + rotary_dim/2``, which is the layout the
    ``cat(half, half)`` cos/sin tables are built in. Anything else rotates the wrong pairs
    without a shape error.

    Args:
        q: Queries, ``[M, nh, hd]``.
        k: Keys, ``[M, nkv, hd]``.
        cos: Cosine for the rows being rotated, ``[M, rotary_dim]`` fp32.
        sin: Sine, same layout as ``cos``.
        q_out: Destination for the rotated queries, ``q``'s shape.
        k_out: Destination for the rotated keys, ``k``'s shape.
        rotary_dim: Channels to rotate; the rest pass through.

    Returns:
        ``q_out``, for call chaining.
    """
    c = cos.to(q.dtype).unsqueeze(1)          # [M, 1, rotary_dim]
    s = sin.to(q.dtype).unsqueeze(1)
    for src, dst in ((q, q_out), (k, k_out)):
        rot = src[..., :rotary_dim]
        half = rotary_dim // 2
        rh = torch.cat([-rot[..., half:], rot[..., :half]], dim=-1)
        dst[..., :rotary_dim].copy_(rot * c + rh * s)
        dst[..., rotary_dim:].copy_(src[..., rotary_dim:])
    return q_out


def _kv_quant(x: torch.Tensor, out_q: torch.Tensor,
              out_s: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 quantisation of ``[M, N]`` with one scale per row.

    This is the chain ``FullAttn._quant`` performs for the int8 KV cache, and it is
    an op rather than model-side torch for one reason: the cache is read by a
    kernel that undoes exactly this quantisation, so the ``1e-5`` floor and the
    ``127`` divisor are an agreement between the writer and the reader. Two
    spellings of it that differ in the last ulp would leave the cache and the
    attention kernel disagreeing about the scale.

    Args:
        x: Activations to quantise, ``[M, N]``.
        out_q: int8 destination, ``[M, N]``, written in place.
        out_s: fp32 destination for the per-row scale, ``[M]``, written in place.

    Returns:
        ``out_q``, for call chaining.
    """
    xf = x.to(torch.float32)
    s = xf.abs().amax(dim=-1).clamp_min(1e-5) / 127.0
    out_s.copy_(s)
    out_q.copy_((xf / s.unsqueeze(-1)).round().clamp_(-127, 127).to(torch.int8))
    return out_q


def _dequant_cache(k: torch.Tensor, kscale: torch.Tensor) -> torch.Tensor:
    """Widen and rescale an int8 KV cache slab to fp32.

    Args:
        k: int8 codes, ``[nkv, S, hd]``.
        kscale: Per-(head, token) fp32 scale, ``[nkv, S]``.

    Returns:
        ``[nkv, S, hd]`` fp32. The scale is applied while widening rather than to
        the attention scores, so the reference does its arithmetic on
        dequantised values -- the more accurate of the two orders, and the one a
        future kernel is measured against.
    """
    return k.to(torch.float32) * kscale.to(torch.float32)[:, :, None]


def _attn_math(q: torch.Tensor, gate: torch.Tensor, k: torch.Tensor,
               v: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor,
               rep: int, scale: float, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Causal gated attention over one row's int8 KV window.

    Args:
        q: Query for this token, ``[nh, hd]``, already rotated and scaled.
        gate: Output gate, ``[nh, hd]``; sigmoid is applied here.
        k: int8 keys, ``[nkv, S, hd]``.
        v: int8 values, ``[nkv, S, hd]``.
        kscale: fp32 K scale, ``[nkv, S]``.
        vscale: fp32 V scale, ``[nkv, S]``.
        rep: Query heads per KV head (``nh // nkv``).
        scale: ``hd ** -0.5``. The caller has already folded it into nothing, so
            it is applied here and not by ``q``.
        keep: Optional bool ``[S]`` key mask, ``True`` = participate; ``None`` is
            exact full attention. A row whose mask keeps no key has no defined
            softmax denominator, same as the kernel.

    Returns:
        ``[nh, hd]`` gated output in ``q``'s dtype.
    """
    nh, hd = q.shape
    nkv = k.shape[0]
    qf = q.float().reshape(nkv, rep, hd)
    kf = _dequant_cache(k, kscale)
    vf = _dequant_cache(v, vscale)
    scores = torch.einsum("ghd,gsd->ghs", qf, kf) * scale
    if keep is not None:
        scores = scores.masked_fill(~keep[None, None, :], NEG_INF)
    probs = scores.softmax(-1)
    out = torch.einsum("ghs,gsd->ghd", probs, vf).reshape(nh, hd)
    return (out * gate.float().sigmoid()).to(q.dtype)


def _slice_window(pos: torch.Tensor, total: int) -> int:
    """Number of cache entries a token at ``pos`` can see.

    Args:
        pos: 1-element long tensor holding the token index.
        total: Entries available in the cache.

    Returns:
        ``pos + 1`` clamped into ``[1, total]``. Reading only the visible window
        is numerically identical to masking the tail (masked softmax weights are
        exactly zero) and it keeps a CPU reference run from touching the whole
        256k window every step.
    """
    return max(1, min(int(pos.reshape(-1)[0]) + 1, total))


def _attn_decode(q: torch.Tensor, gate: torch.Tensor, kcache: torch.Tensor,
                 vcache: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor,
                 out: torch.Tensor, pos: torch.Tensor, rep: int, scale: float,
                 part_acc: torch.Tensor | None = None,
                 part_ml: torch.Tensor | None = None,
                head_major: bool = False) -> torch.Tensor:
    """One decode token over the dense int8 KV cache.

    Args:
        q: Query, ``[nh, hd]``.
        gate: Output gate, ``[nh, hd]``.
        kcache: int8 keys, ``[nkv, max_seq, hd]``.
        vcache: int8 values, ``[nkv, max_seq, hd]``.
        kscale: fp32 K scale, ``[nkv, max_seq]``.
        vscale: fp32 V scale, ``[nkv, max_seq]``.
        out: Output buffer, ``[nh, hd]``, written in place.
        pos: 1-element long tensor; the token index and the causal bound.
        rep: Query heads per KV head.
        scale: ``hd ** -0.5``.
        part_acc: Split-K accumulator. Ignored: the reference does not split.
        part_ml: Split-K running max/denominator. Ignored, same reason.

    Returns:
        ``out``, for call chaining.
    """
    n = _slice_window(pos, kcache.shape[1])
    res = _attn_math(q, gate, kcache[:, :n], vcache[:, :n],
                     kscale[:, :n], vscale[:, :n], rep, scale)
    out.copy_(res)
    return out


def _attn_paged(q: torch.Tensor, gate: torch.Tensor, kpool: torch.Tensor,
                vpool: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor,
                pos2slot: torch.Tensor, out: torch.Tensor, pos: torch.Tensor,
                max_pos: int, rep: int, scale: float,
                part_acc: torch.Tensor | None = None,
                part_ml: torch.Tensor | None = None,
                head_major: bool = False) -> torch.Tensor:
    """One decode token over a layer's paged int8 pool.

    Args:
        q: Query, ``[nh, hd]``.
        gate: Output gate, ``[nh, hd]``.
        kpool: This layer's int8 K pool, ``[nslots, nkv, hd]``.
        vpool: This layer's int8 V pool, ``[nslots, nkv, hd]``.
        kscale: fp32 K scale, ``[nslots, nkv]``.
        vscale: fp32 V scale, ``[nslots, nkv]``.
        pos2slot: This row's slot map, ``[max_pos]``; only the first ``pos + 1``
            entries are read, so the tail may still hold another sequence's slots.
        out: Output buffer, ``[nh, hd]``, written in place.
        pos: 1-element long tensor; the token index and the causal bound.
        max_pos: Window length, i.e. the stride of a slot map row.
        rep: Query heads per KV head.
        scale: ``hd ** -0.5``.
        part_acc: Split-K accumulator. Ignored.
        part_ml: Split-K running max/denominator. Ignored.

    Returns:
        ``out``, for call chaining.
    """
    n = _slice_window(pos, min(max_pos, pos2slot.numel()))
    slots = pos2slot[:n].long()
    k = (kpool.index_select(1, slots) if head_major else kpool.index_select(0, slots).permute(1, 0, 2))
    v = (vpool.index_select(1, slots) if head_major else vpool.index_select(0, slots).permute(1, 0, 2))
    ks = (kscale.index_select(1, slots) if head_major else kscale.index_select(0, slots).permute(1, 0))
    vs = (vscale.index_select(1, slots) if head_major else vscale.index_select(0, slots).permute(1, 0))
    out.copy_(_attn_math(q, gate, k, v, ks, vs, rep, scale))
    return out


def _attn_paged_batch(q: torch.Tensor, gate: torch.Tensor, kpool: torch.Tensor,
                      vpool: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor,
                      slots: torch.Tensor, context_lens: torch.Tensor,
                      out: torch.Tensor, max_seq: int, rep: int, scale: float,
                      part_acc: torch.Tensor | None = None,
                      part_ml: torch.Tensor | None = None,
                      head_major: bool = False) -> torch.Tensor:
    """One decode token for a bucket of rows, each with its own context length.

    Args:
        q: Queries, ``[B, nh, hd]``.
        gate: Output gates, ``[B, nh, hd]``.
        kpool: This layer's int8 K pool, ``[nslots, nkv, hd]``.
        vpool: This layer's int8 V pool, ``[nslots, nkv, hd]``.
        kscale: fp32 K scale, ``[nslots, nkv]``.
        vscale: fp32 V scale, ``[nslots, nkv]``.
        slots: Per-row slot maps, ``[B, max_seq]``.
        context_lens: Per-row key count, ``[B]`` int32. Row ``b`` reads only the
            first ``context_lens[b]`` entries of its own map.
        out: Output buffer, ``[B, nh, hd]``, written in place.
        max_seq: Window length, i.e. the row stride of ``slots``.
        rep: Query heads per KV head.
        scale: ``hd ** -0.5``.
        part_acc: Split-K accumulator. Ignored.
        part_ml: Split-K running max/denominator. Ignored.

    Returns:
        ``out``, for call chaining.
    """
    for b in range(q.shape[0]):
        n = max(0, min(int(context_lens[b]), max_seq))
        if n == 0:
            # A row with no context has no attention to compute; the kernel writes
            # the gated bias of an empty softmax, which is zero because the output
            # gate multiplies a zero weighted sum.
            out[b].zero_()
            continue
        win = slots[b, :n].long()
        k = (kpool.index_select(1, win) if head_major else kpool.index_select(0, win).permute(1, 0, 2))
        v = (vpool.index_select(1, win) if head_major else vpool.index_select(0, win).permute(1, 0, 2))
        ks = (kscale.index_select(1, win) if head_major else kscale.index_select(0, win).permute(1, 0))
        vs = (vscale.index_select(1, win) if head_major else vscale.index_select(0, win).permute(1, 0))
        out[b].copy_(_attn_math(q[b], gate[b], k, v, ks, vs, rep, scale))
    return out


def _attn_paged_multi_q(q: torch.Tensor, gate: torch.Tensor, kpool: torch.Tensor,
                        vpool: torch.Tensor, kscale: torch.Tensor, vscale: torch.Tensor,
                        slots: torch.Tensor, ctx_lens: torch.Tensor,
                        out: torch.Tensor, max_seq: int, rep: int, scale: float,
                        part_acc: torch.Tensor | None = None,
                        part_ml: torch.Tensor | None = None,
                        block_mask: torch.Tensor | None = None,
                        mask_block: int = 64,
                       head_major: bool = False) -> torch.Tensor:
    """Speculative verify: ``c`` draft queries per row share one pass over that row's history.

    Args:
        q: Draft queries, ``[B, c, nh, hd]``, already rotated and scaled.
        gate: Output gates, same shape as ``q``.
        kpool: This layer's int8 K pool, ``[nslots, nkv, hd]``.
        vpool: This layer's int8 V pool, ``[nslots, nkv, hd]``.
        kscale: fp32 K scale, ``[nslots, nkv]``.
        vscale: fp32 V scale, ``[nslots, nkv]``.
        slots: Per-row slot maps, ``[B, max_seq]``.
        ctx_lens: Per-row history length, ``[B]`` int32. Query ``j`` sees
            ``ctx_lens[b] + j + 1`` keys: the history plus the drafts up to and
            including itself, so each query is bit-identical to decoding that
            token alone.
        out: Output buffer, ``[B, c, nh, hd]``, written in place.
        max_seq: Window length, i.e. the row stride of ``slots``.
        rep: Query heads per KV head.
        scale: ``hd ** -0.5``.
        part_acc: Split-K accumulator. Ignored.
        part_ml: Split-K running max/denominator. Ignored.
        block_mask: Optional uint8 ``[B, n_blocks]`` keep-mask (1 = keep), block
            size ``mask_block``. ``None`` or an empty tensor is exact attention.
        mask_block: Block size the mask is expressed in.

    Returns:
        ``out``, for call chaining.
    """
    bsz, c = q.shape[0], q.shape[1]
    for b in range(bsz):
        base = int(ctx_lens[b])
        keep_full = None
        if block_mask is not None and block_mask.numel() > 0:
            keep_full = block_mask[b].bool().repeat_interleave(int(mask_block))
        for j in range(c):
            n = min(base + j + 1, max_seq)
            if n <= 0:
                out[b, j].zero_()
                continue
            keep = None
            if keep_full is not None:
                keep = keep_full[:n]
                if keep.numel() < n:
                    keep = F.pad(keep, (0, n - keep.numel()))
            win = slots[b, :n].long()
            k = (kpool.index_select(1, win) if head_major else kpool.index_select(0, win).permute(1, 0, 2))
            v = (vpool.index_select(1, win) if head_major else vpool.index_select(0, win).permute(1, 0, 2))
            ks = (kscale.index_select(1, win) if head_major else kscale.index_select(0, win).permute(1, 0))
            vs = (vscale.index_select(1, win) if head_major else vscale.index_select(0, win).permute(1, 0))
            out[b, j].copy_(_attn_math(q[b, j], gate[b, j], k, v, ks, vs,
                                       rep, scale, keep))
    return out


def _conv1d_silu(conv_w: torch.Tensor, x: torch.Tensor, conv_state: torch.Tensor,
                 out: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv1d (kernel 4) fused with SiLU, for one token.

    Args:
        conv_w: Per-channel taps, ``[C, K]`` fp32, oldest tap first.
        x: This token's projection, ``[C]``.
        conv_state: The previous ``K - 1`` tokens, ``[C, K - 1]`` fp32; shifted in
            place so it is the mixer's short-term memory across steps.
        out: Output buffer, ``[C]`` fp32, written in place.

    Returns:
        ``out``, for call chaining.
    """
    win = torch.cat([conv_state, x.to(conv_state.dtype).reshape(-1, 1)], dim=1)
    conv_state.copy_(win[:, 1:])
    out.copy_(F.silu((win * conv_w).sum(-1)))
    return out


def _conv1d_silu_seq(conv_w: torch.Tensor, x: torch.Tensor,
                     conv_state: torch.Tensor) -> torch.Tensor:
    """The same depthwise conv over a prefill chunk, carrying the window across chunks.

    Args:
        conv_w: Per-channel taps, ``[C, K]`` fp32.
        x: Chunk projections, ``[T, C]``.
        conv_state: Previous ``K - 1`` tokens, ``[C, K - 1]`` fp32; updated in
            place to the last ``K - 1`` rows of ``state + x``, which is what makes
            a chunked prefill agree with a one-shot prefill.

    Returns:
        ``[T, C]`` fp32 conv+SiLU output; fp32 because the delta scan downstream
        accumulates across the chunk.
    """
    kernel = conv_w.shape[1]
    seq = torch.cat([conv_state.t(), x.to(torch.float32)], dim=0)      # [K-1+T, C]
    conv_state.copy_(seq[-(kernel - 1):].t())
    win = seq.unfold(0, kernel, 1)                                     # [T, C, K]
    return F.silu((win * conv_w).sum(-1))


def _conv1d_silu_batch(conv_w: torch.Tensor, x: torch.Tensor,
                       conv_state: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Batched :func:`_conv1d_silu`: ``B`` rows, one conv window per row.

    Args:
        conv_w: Per-channel taps, ``[C, K]`` fp32, shared by every row.
        x: One token per row, ``[B, C]``.
        conv_state: Per-row windows, ``[B, C, K - 1]`` fp32; shifted in place.
        out: Output buffer, ``[B, C]`` fp32, written in place.

    Returns:
        ``out``, for call chaining.
    """
    for b in range(x.shape[0]):
        _conv1d_silu(conv_w, x[b], conv_state[b], out[b])
    return out


def _head_prep(q: torch.Tensor, k: torch.Tensor, b: torch.Tensor,
               a: torch.Tensor, neg_expA: torch.Tensor, dt_bias: torch.Tensor,
               qscale: float, rep: int) -> tuple[torch.Tensor, torch.Tensor,
                                                 torch.Tensor, torch.Tensor]:
    """Normalise, head-expand and gate one step's query/key/beta/decay.

    Args:
        q: Query per key head, ``[..., num_k, dk]``.
        k: Key per key head, ``[..., num_k, dk]``.
        b: Beta logits, ``[..., num_v]``.
        a: Decay logits, ``[..., num_v]``.
        neg_expA: ``-exp(A_log)``, ``[num_v]`` fp32.
        dt_bias: Decay bias, ``[num_v]`` fp32.
        qscale: ``dk ** -0.5``, applied to the query only.
        rep: Value heads per key head.

    Returns:
        ``(q_norm, k_norm, beta, g)`` with the q/k head axis expanded to
        ``num_v``. ``g`` is ``<= 0`` by construction: a decay per step, never a
        growth. The RMS floor is ``1e-6`` because the checkpoint's normalisation
        uses it and a zero-norm head would otherwise divide by zero.
    """
    qf = q.float()
    kf = k.float()
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=-2)
        kf = kf.repeat_interleave(rep, dim=-2)
    qn = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * qscale
    kn = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    beta = b.float().sigmoid()
    g = neg_expA * F.softplus(a.float() + dt_bias)
    return qn, kn, beta, g


def _delta_prologue(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    b: torch.Tensor, a: torch.Tensor,
                    neg_expA: torch.Tensor, dt_bias: torch.Tensor,
                    q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor,
                    beta: torch.Tensor, g: torch.Tensor,
                    qscale: float, rep: int) -> None:
    """:func:`_head_prep` for one token, written into the caller's fp32 buffers.

    Args:
        q: Query per key head, ``[num_k, dk]``.
        k: Key per key head, ``[num_k, dk]``.
        v: Value per value head, ``[num_v, dv]``; already at the value-head
            count, so it is only widened.
        b: Beta logits, ``[num_v]``.
        a: Decay logits, ``[num_v]``.
        neg_expA: ``-exp(A_log)``, ``[num_v]`` fp32.
        dt_bias: Decay bias, ``[num_v]`` fp32.
        q_out: Output query, ``[num_v, dk]`` fp32.
        k_out: Output key, ``[num_v, dk]`` fp32.
        v_out: Output value, ``[num_v, dv]`` fp32.
        beta: Output write strength, ``[num_v]`` fp32.
        g: Output log decay ``<= 0``, ``[num_v]`` fp32.
        qscale: ``dk ** -0.5``.
        rep: Value heads per key head.

    Returns:
        Nothing. Every output buffer is written in place, because the caller keeps
        these buffers at fixed addresses for graph capture.
    """
    qn, kn, bt, gt = _head_prep(q, k, b, a, neg_expA, dt_bias, qscale, rep)
    q_out.copy_(qn)
    k_out.copy_(kn)
    v_out.copy_(v.float())
    beta.copy_(bt)
    g.copy_(gt)


def _delta_prologue_batch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          b: torch.Tensor, a: torch.Tensor,
                          neg_expA: torch.Tensor, dt_bias: torch.Tensor,
                          q_out: torch.Tensor, k_out: torch.Tensor,
                          v_out: torch.Tensor, beta: torch.Tensor,
                          g: torch.Tensor, qscale: float, rep: int) -> None:
    """Batched :func:`_delta_prologue`: a leading row dim on every argument.

    Args:
        q: Query per key head, ``[B, num_k, dk]``.
        k: Key per key head, ``[B, num_k, dk]``.
        v: Value per value head, ``[B, num_v, dv]``.
        b: Beta logits, ``[B, num_v]``.
        a: Decay logits, ``[B, num_v]``.
        neg_expA: ``-exp(A_log)``, ``[num_v]``, shared by every row.
        dt_bias: Decay bias, ``[num_v]``, shared by every row.
        q_out: Output query, ``[B, num_v, dk]`` fp32.
        k_out: Output key, ``[B, num_v, dk]`` fp32.
        v_out: Output value, ``[B, num_v, dv]`` fp32.
        beta: Output write strength, ``[B, num_v]`` fp32.
        g: Output log decay ``<= 0``, ``[B, num_v]`` fp32.
        qscale: ``dk ** -0.5``.
        rep: Value heads per key head.

    Returns:
        Nothing. Buffers are written in place; row ``b`` is identical to
        :func:`_delta_prologue` on that row.
    """
    qn, kn, bt, gt = _head_prep(q, k, b, a, neg_expA, dt_bias, qscale, rep)
    q_out.copy_(qn)
    k_out.copy_(kn)
    v_out.copy_(v.float())
    beta.copy_(bt)
    g.copy_(gt)


def _delta_prep_seq(qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
                    neg_expA: torch.Tensor, dt_bias: torch.Tensor,
                    q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor,
                    beta: torch.Tensor, g: torch.Tensor,
                    qscale: float, rep: int) -> None:
    """Prefill head prep: split the fused conv output and emit the head-major layout.

    Args:
        qkv: Conv output, ``[T, conv_dim]``, holding q/k/v end to end.
        b: Beta logits, ``[T, num_v]``.
        a: Decay logits, ``[T, num_v]``.
        neg_expA: ``-exp(A_log)``, ``[num_v]`` fp32.
        dt_bias: Decay bias, ``[num_v]`` fp32.
        q_out: Output query, ``[num_v, T, dk]`` fp32.
        k_out: Output key, ``[num_v, T, dk]`` fp32.
        v_out: Output value, ``[num_v, T, dv]`` fp32.
        beta: Output write strength, ``[num_v, T]`` fp32.
        g: Output log decay ``<= 0``, ``[num_v, T]`` fp32.
        qscale: ``dk ** -0.5``.
        rep: Value heads per key head.

    Returns:
        Nothing. The head-major outputs are the layout the chunked delta scan
        reads directly, which is why this op exists instead of a transpose at the
        call site.
    """
    num_v, T, dk = q_out.shape
    dv = v_out.shape[2]
    num_k = num_v // rep
    kdim = num_k * dk
    qf = qkv[:, :kdim].reshape(T, num_k, dk)
    kf = qkv[:, kdim:2 * kdim].reshape(T, num_k, dk)
    vf = qkv[:, 2 * kdim:].reshape(T, num_v, dv)
    qn, kn, bt, gt = _head_prep(qf, kf, b, a, neg_expA, dt_bias, qscale, rep)
    q_out.copy_(qn.transpose(0, 1).contiguous())
    k_out.copy_(kn.transpose(0, 1).contiguous())
    v_out.copy_(vf.float().transpose(0, 1).contiguous())
    beta.copy_(bt.transpose(0, 1).contiguous())
    g.copy_(gt.transpose(0, 1).contiguous())


def _delta_step(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                beta: torch.Tensor, g: torch.Tensor, st: torch.Tensor,
                out: torch.Tensor) -> torch.Tensor:
    """One gated delta update of a per-head recurrent state, in place.

    The rule is ``st <- st * exp(g)``, then ``st <- st + k (v - st^T k)^T beta``,
    and the output is ``st^T q`` read *after* the update, so a token sees its own
    write.

    Args:
        q: Normalised query, ``[num_v, dk]``.
        k: Normalised key, ``[num_v, dk]``.
        v: Value, ``[num_v, dv]``.
        beta: Write strength in ``[0, 1]``, ``[num_v]``.
        g: Log decay ``<= 0``, ``[num_v]``.
        st: Recurrent state ``[num_v, dk, dv]`` fp32, updated in place.
        out: Output buffer ``[num_v, dv]`` fp32, written in place.

    Returns:
        ``out``, for call chaining.
    """
    st.mul_(g.float().exp()[:, None, None])
    kv = (st * k.float()[:, :, None]).sum(-2)                  # [num_v, dv]
    d = (v.float() - kv) * beta.float()[:, None]
    st.add_(k.float()[:, :, None] * d[:, None, :])
    out.copy_((st * q.float()[:, :, None]).sum(-2))
    return out


def _delta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
           g: torch.Tensor, st: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Single-row :func:`_delta_step`, the decode path of the linear mixer.

    Args:
        q: Normalised query, ``[num_v, dk]``.
        k: Normalised key, ``[num_v, dk]``.
        v: Value, ``[num_v, dv]``.
        beta: Write strength, ``[num_v]``.
        g: Log decay, ``[num_v]``.
        st: Recurrent state ``[num_v, dk, dv]`` fp32, updated in place. It has no
            closed-form rewind, so a caller that must roll back snapshots it.
        out: Output buffer ``[num_v, dv]`` fp32, written in place.

    Returns:
        ``out``, for call chaining.
    """
    return _delta_step(q, k, v, beta, g, st, out)


def _delta_batch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 beta: torch.Tensor, g: torch.Tensor, st: torch.Tensor,
                 out: torch.Tensor) -> torch.Tensor:
    """Batched :func:`_delta`: one state row per batch entry, kept independent.

    Args:
        q: Normalised query, ``[B, num_v, dk]``.
        k: Normalised key, ``[B, num_v, dk]``.
        v: Value, ``[B, num_v, dv]``.
        beta: Write strength, ``[B, num_v]``.
        g: Log decay, ``[B, num_v]``.
        st: Recurrent state ``[B, num_v, dk, dv]`` fp32, updated in place.
        out: Output buffer ``[B, num_v, dv]`` fp32, written in place.

    Returns:
        ``out``, for call chaining. Row ``b`` is identical to :func:`_delta` on
        that row, which is the property the batched kernel is measured against.
    """
    for b in range(q.shape[0]):
        _delta_step(q[b], k[b], v[b], beta[b], g[b], st[b], out[b])
    return out


def _delta_record(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  beta: torch.Tensor, g: torch.Tensor, st: torch.Tensor,
                  out: torch.Tensor, record: torch.Tensor, slot: int) -> torch.Tensor:
    alpha = g.float().exp()
    st.mul_(alpha[:, None, None])
    kv = (st * k.float()[:, :, None]).sum(-2)
    update = (v.float() - kv) * beta.float()[:, None]
    st.add_(k.float()[:, :, None] * update[:, None, :])
    out.copy_((st * q.float()[:, :, None]).sum(-2))
    record[slot, :, :k.shape[-1]].copy_(k.float())
    record[slot, :, k.shape[-1]:k.shape[-1] + v.shape[-1]].copy_(update)
    record[slot, :, -1].copy_(alpha)
    return out


def _delta_batch_record(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        beta: torch.Tensor, g: torch.Tensor, st: torch.Tensor,
                        out: torch.Tensor, record: torch.Tensor,
                        slot: int) -> torch.Tensor:
    for b in range(q.shape[0]):
        _delta_record(q[b], k[b], v[b], beta[b], g[b], st[b], out[b],
                      record[b], slot)
    return out


def _delta_commit(base: torch.Tensor, record: torch.Tensor, st: torch.Tensor,
                  steps: int) -> torch.Tensor:
    dk = base.shape[-2]
    dv = base.shape[-1]
    st.copy_(base)
    for t in range(int(steps)):
        row = record[t]
        k = row[:, :dk]
        update = row[:, dk:dk + dv]
        alpha = row[:, -1]
        st.mul_(alpha[:, None, None])
        st.add_(k[:, :, None] * update[:, None, :])
    return st


def _delta_normed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  b: torch.Tensor, a: torch.Tensor,
                  neg_expA: torch.Tensor, dt_bias: torch.Tensor,
                  z: torch.Tensor, nw: torch.Tensor, st: torch.Tensor,
                  out: torch.Tensor, qscale: float, rep: int,
                  record: torch.Tensor | None = None, slot: int = 0) -> torch.Tensor:
    """Head prep, recurrence and gated norm for one decode token.

    The three-stage spelling allocates ``q_pro``/``k_pro``/``v_pro``/``beta``/``g``
    as fp32 scratch, then ``delta_out``, and re-reads each: about 48 KB round
    tripped per layer per token. This is the same arithmetic with every
    intermediate kept local, which is what the fused kernel does, so the two agree
    by construction and this doubles as the specification.

    Args:
        q: Query per key head, ``[num_k, dk]``.
        k: Key per key head, ``[num_k, dk]``.
        v: Value per value head, ``[num_v, dv]``.
        b: Beta logits, ``[num_v]``.
        a: Decay logits, ``[num_v]``.
        neg_expA: ``-exp(A_log)``, ``[num_v]`` fp32.
        dt_bias: Decay bias, ``[num_v]`` fp32.
        z: Gate projection for the output norm, ``[num_v, dv]``.
        nw: Gated-norm gain, ``[dv]``, per value head rather than flattened.
        st: Recurrent state ``[num_v, dk, dv]`` fp32, updated in place.
        out: Output buffer ``[num_v, dv]`` fp32, written in place with the normed
            result.
        qscale: ``dk ** -0.5``.
        rep: Value heads per key head.

    Returns:
        ``out``, for call chaining.
    """
    qn, kn, beta, g = _head_prep(q, k, b, a, neg_expA, dt_bias, qscale, rep)
    vf = v.float()
    dh = torch.empty_like(vf)
    if record is None:
        _delta_step(qn, kn, vf, beta, g, st, dh)
    else:
        _delta_record(qn, kn, vf, beta, g, st, dh, record, slot)
    out.copy_(_rms_norm_gated(dh, nw, z.float(), 1e-6))
    return out


def _delta_normed_seq(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      b: torch.Tensor, a: torch.Tensor,
                      neg_expA: torch.Tensor, dt_bias: torch.Tensor,
                      z: torch.Tensor, nw: torch.Tensor, st: torch.Tensor,
                      out: torch.Tensor, qscale: float, rep: int,
                      record: torch.Tensor | None = None,
                      slot: int = 0) -> torch.Tensor:
    """按 step 维依次调用 :func:`_delta_normed`，状态在 step 之间延续。

    参考实现就是逐 step 调用，所以它同时也是「一次启动跑完 c 个 token」这个算子
    的规格：两者必须给出同一批数字。

    Args:
        q, k: ``[steps, num_k, dk]``。
        v: ``[steps, num_v, dv]``。
        b, a: ``[steps, num_v]``。
        z: ``[steps, num_v, dv]`` 输出归一化的门。
        st: ``[num_v, dk, dv]``，跨 step 延续并原地更新。
        out: ``[steps, num_v, dv]``。
        qscale: ``dk ** -0.5``。
        rep: 每个键头对应的值头数。
        record: 可选 ``[width, num_v, dk + dv + 1]`` 更新日志。
        slot: 第一个 step 的日志位置。

    Returns:
        ``out``，便于调用链串接。
    """
    for i in range(int(q.shape[0])):
        _delta_normed(q[i], k[i], v[i], b[i], a[i], neg_expA, dt_bias, z[i], nw, st,
                      out[i], qscale, rep, record, slot + i)
    return out


def _triangular_solve(lower: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``A X = B`` for a unit-lower-triangular ``A``.

    The chunked delta rule needs ``A^-1 B`` once per chunk per layer, where ``A``
    is ``I`` plus strictly-lower products and is therefore unit triangular.

    This is the specification, so it states the library call the op exists to hide:
    on ROCm/CUDA builds ``torch.linalg.solve_triangular`` is the fastest correct
    answer and this is what a backend should match. On CoreX it is unavailable --
    that build loads cuSOLVER from a hardcoded path that does not exist on the
    cluster -- which is precisely why the operation belongs in the contract instead
    of in ``ops/delta.py``: the fallback is a platform fact, not model maths.

    Args:
        lower: ``[bn, L, L]`` unit-lower-triangular coefficient matrix. The upper
            triangle and the diagonal are ignored, as in the library call.
        rhs: ``[bn, L, n]`` right-hand side.

    Returns:
        ``[bn, L, n]`` in ``rhs``'s dtype.
    """
    return torch.linalg.solve_triangular(lower, rhs, upper=False,
                                         unitriangular=True)


def _hyper_norm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor,
                hidden: int, hc: int, eps: float = 1e-6) -> torch.Tensor:
    """Grouped zero-centred RMSNorm of the hyper-connection residual stream.

    Every ``hidden`` elements of the last axis is its own RMS group. The grouping is
    semantics, not a blocking choice: the ``hc`` streams of the residual have
    different scales and keeping them apart is the whole reason the structure
    exists. Normalising the flattened width instead yields a plausible-looking
    number that silently flattens those scales, which is the failure this signature
    is shaped to prevent -- ``rms_norm`` cannot express it.

    Arithmetic order matches the kernel: fp32 square mean, fp32 ``rsqrt``, multiply
    by ``1 + w`` in fp32, and a single rounding back to ``x``'s dtype.

    Args:
        x: Residual stream, ``[rows, hidden * hc]``, contiguous.
        w: Zero-centred weight, ``[hidden * hc]`` fp32, applied as ``1 + w``.
        out: Destination, same shape and dtype as ``x``, written in place.
        hidden: Width of one stream.
        hc: Number of streams.
        eps: Variance floor.

    Returns:
        ``out``, for call chaining.

    Raises:
        ValueError: The width is not ``hidden * hc``. Broadcasting would otherwise
            rescale the wrong stream while every shape still checks out.
    """
    if x.shape[-1] != hidden * hc:
        raise ValueError(
            f"residual stream width {x.shape[-1]} != hidden*hc {hidden * hc}")
    xf = x.to(torch.float32).reshape(*x.shape[:-1], hc, hidden)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    gain = (1.0 + w.to(torch.float32)).reshape(hc, hidden)
    out.copy_((xf * inv * gain).reshape(*x.shape[:-1], hidden * hc).to(x.dtype))
    return out


def _hyper_down(normed: torch.Tensor, wt: torch.Tensor, out: torch.Tensor,
                hc: int) -> torch.Tensor:
    """Read-gate down projection followed by ``silu(v / hc)``.

    ``wt`` arrives in the checkpoint layout ``[lowrank, K]``, the same ``[N, K]``
    the rest of the contract uses and the default of ``caps.weight_layout``; a
    backend whose kernel wants ``[K, N]`` transposes it inside that one op on its
    own side. The division by ``hc`` must precede ``silu`` -- silu
    is not linear, so applying it first is a different curve with unchanged shapes.

    Args:
        normed: Normalised activation, ``[rows, K]``.
        wt: Down weight, ``[lowrank, K]``, contiguous, same dtype as ``normed``.
        out: Destination, ``[rows, lowrank]``, written in place.
        hc: Number of residual streams, i.e. the read-gate divisor.

    Returns:
        ``out``, for call chaining.

    Raises:
        ValueError: ``wt``'s K does not match the activation width.
    """
    if wt.shape[-1] != normed.shape[-1]:
        raise ValueError(
            f"down weight has K={wt.shape[-1]}, activation has K={normed.shape[-1]}")
    # fp32 累加、末尾只舍入一次：内核也是这样，bf16 矩阵乘在这里会比内核多一次舍入。
    scaled = (normed.to(torch.float32) @ wt.to(torch.float32).t()) / hc
    out.copy_(F.silu(scaled).to(normed.dtype))
    return out


def _hyper_up(normed: torch.Tensor, up_wt: torch.Tensor, low: torch.Tensor,
              inj_wt: torch.Tensor, mixed: torch.Tensor, inject: torch.Tensor,
              hidden: int, hc: int, lowrank: int) -> torch.Tensor:
    """Read-gate up projection plus the weighted stream mean, and the write gate.

    Three independent things can be wired wrong here while every shape stays
    correct, which is why the reference spells all three out:

    * the collapse is a **mean** over streams, not a sum -- a sum scales the read
      gate by ``hc``;
    * the write gate is ``2 * sigmoid(dot / hc)`` -- the ``2`` makes a zero input
      give weight 1, so the initialisation is the plain residual add, and the
      division by ``hc`` must be inside the sigmoid or the gate saturates;
    * both gates read the *normalised* state, not the raw stream.

    Args:
        normed: Normalised activation, ``[rows, hidden * hc]``.
        up_wt: Up weight, ``[hidden * hc, lowrank]``, contiguous.
        low: Down output, ``[rows, lowrank]``.
        inj_wt: Write-gate weight, ``[hc, hidden * hc]``, contiguous.
        mixed: Destination for the collapsed stream, ``[rows, hidden]``.
        inject: Destination for the write gate, ``[rows, hc]`` fp32.
        hidden: Width of one stream.
        hc: Number of streams.
        lowrank: Rank of the down projection.

    Returns:
        ``mixed``, for call chaining.

    Raises:
        ValueError: The widths do not describe ``hidden``/``hc``/``lowrank``.
    """
    wide = hidden * hc
    if normed.shape[-1] != wide or low.shape[-1] != lowrank:
        raise ValueError(
            f"hyper_up got normed width {normed.shape[-1]} (want {wide}) and "
            f"low rank {low.shape[-1]} (want {lowrank})")
    if up_wt.shape != (wide, lowrank) or inj_wt.shape != (hc, wide):
        raise ValueError(
            f"hyper_up weights are {tuple(up_wt.shape)} and {tuple(inj_wt.shape)}, "
            f"expected {(wide, lowrank)} and {(hc, wide)}")
    nf = normed.to(torch.float32)
    gate = torch.sigmoid(low.to(torch.float32) @ up_wt.to(torch.float32).t())
    streams = gate.reshape(*normed.shape[:-1], hc, hidden)
    normed_streams = nf.reshape(*normed.shape[:-1], hc, hidden)
    mixed.copy_((streams * normed_streams).mean(dim=-2).to(normed.dtype))
    inject.copy_(2.0 * torch.sigmoid(nf @ inj_wt.to(torch.float32).t() / hc))
    return mixed


def build(caps: Caps | None = None) -> Ops:
    """Build the reference op table.

    Args:
        caps: Capability record whose ``weight_dtype`` the ``linear*`` ops use to
            dequantise int8 weights. ``None`` uses this module's own record; a
            native backend passes its own, so a merged table dequantises to that
            backend's weight dtype rather than to the reference's.

    Returns:
        A table with every contract entry callable. The reference never leaves a gap:
        a missing entry here would be a hole in the safety net that every other
        backend relies on.
    """
    c = _CAPS if caps is None else caps
    linear = functools.partial(_linear, weight_dtype=c.weight_dtype)
    return Ops(
        linear=linear,
        linear_m=linear,
        linear_m_verify=linear,
        linear_prefill=linear,
        rms_norm=_rms_norm,
        rms_norm_gated=_rms_norm_gated,
        add_rms_norm=_add_rms_norm,
        kv_quant=_kv_quant,
        kv_store=_kv_store,
        silu_mul=_silu_mul,
        kv_pool_store=_kv_pool_store,
        shared_gate_scale=_shared_gate_scale,
        rope_apply=_rope_apply,
        attn_decode=_attn_decode,
        attn_paged=_attn_paged,
        attn_paged_batch=_attn_paged_batch,
        attn_paged_multi_q=_attn_paged_multi_q,
        conv1d_silu=_conv1d_silu,
        conv1d_silu_seq=_conv1d_silu_seq,
        conv1d_silu_batch=_conv1d_silu_batch,
        delta_prologue=_delta_prologue,
        delta_prologue_batch=_delta_prologue_batch,
        delta_prep_seq=_delta_prep_seq,
        delta=_delta,
        delta_record=_delta_record,
        delta_batch=_delta_batch,
        delta_batch_record=_delta_batch_record,
        delta_commit=_delta_commit,
        delta_normed=_delta_normed,
        delta_normed_seq=_delta_normed_seq,
        triangular_solve=_triangular_solve,
        moe_grouped=functools.partial(_moe_grouped, weight_dtype=c.weight_dtype),
        # int8 专家栈（``QWeightMoE``）走同一份参考实现：它按 ``offsets`` 逐段取专家、
        # 反量化到计算 dtype 再做一次 ``F.linear``。差别只在激活不量化——参考语义里
        # 没有那一步，所以它的输出是「无激活量化」的上界，与内核的差就是量化误差本身。
        moe_grouped_i8=functools.partial(_moe_grouped, weight_dtype=c.weight_dtype),
        moe_grouped_i8_merge=functools.partial(_moe_grouped_merge,
                                               weight_dtype=c.weight_dtype),
        moe_gather_sum=_moe_gather_sum,
        moe_router=_moe_router,
        # 参考后端不实现这个合成入口：它是「同一串参考算子少跨几次语言边界」的加速形态，
        # 语义与逐个调用完全一致。在这里给一个能跑的替代只会掩盖「有人以为参考路径也走它」。
        moe_decode_block=_moe_decode_block,
        hyper_norm=_hyper_norm,
        hyper_down=_hyper_down,
        hyper_up=_hyper_up,
    )


def fill(partial: Ops, caps: Caps) -> Ops:
    """Complete a native backend's table with reference implementations.

    Args:
        partial: A native backend's table; ``None`` marks an op it has no kernel
            for.
        caps: The *caller's* capability record, so the reference entries fill in
            with that backend's dtypes and device rather than this module's.

    Returns:
        A total table: native entries are kept, everything else is the reference
        implementation. This is the one place where "no kernel here" is turned
        into "run the spec", which is what keeps model code free of availability
        checks.
    """
    base = build(caps)
    return Ops(**{name: (getattr(partial, name) or getattr(base, name))
                  for name in Ops.NAMES})


#: The reference backend's own total table, memoised because every process that
#: falls back needs the same one and rebuilding it per call would allocate 18
#: closures on the decode path.
_OPS = build(_CAPS)

#: Backend identifier, mirroring :data:`NAME` for the ``Backend`` protocol.
name = NAME

#: Device every allocation for this backend goes on. The reference is CPU-bound by
#: definition, but the attribute exists so ``backends.device()`` works uniformly.
device = make_device(_CAPS)


def probe() -> bool:
    """The reference backend is always present: it is plain torch.

    Returns:
        Always ``True``, which is what makes it the guaranteed last candidate in
        the selection order.
    """
    return True


def usable() -> bool:
    """Always usable: torch is already imported by the time this is asked.

    Returns:
        Always ``True``. Nothing has to be built, which is the property that lets
        ``import coffin.backends`` work on a host with no accelerator.
    """
    return True


def reason() -> str:
    """The reference backend cannot be unusable.

    Returns:
        Always ``""``.
    """
    return ""


def ops() -> Ops:
    """Return the reference table.

    Returns:
        The memoised all-27 table. Every entry is callable.
    """
    return _OPS


def caps() -> Caps:
    """Return the reference capability record.

    Returns:
        A record with ``device="cpu"``, no native ops, no graph capture and no
        autotune, so model code takes its generic path everywhere.
    """
    return _CAPS


#: Names this backend serves natively. Empty by definition; listed so a caller can
#: tell "reference" apart from a native backend without importings its module.
NATIVE: frozenset[str] = frozenset()

#: Exported surface of the backend module, matching what ``registry`` calls.
__all__ = ["NAME", "NATIVE", "build", "caps", "device", "fill", "name", "ops",
           "probe", "reason", "usable"]
