"""把 checkpoint 的张量装进 qwen4exp 的模型，并按 EP 切分专家。

这一层不碰硬件、也不碰 ``safetensors``：它只认一个张量源
源可以是内存字典（测试用）、safetensors 分片目录（集群用），或者 int8 量化产物。
把"从哪读"和"怎么装"分开，是唯一能在纯 CPU 开发机上验证加载路径的办法——真实
权重是 360 GB，本机连一个分片都放不下。

装的过程中做三件事，每一件错了都不会当场报错、只会在前向里变成垃圾：

1. **名字映射**：checkpoint 的文本塔在 ``model.language_model.`` 下（多模态包装），
   而引擎的 ``CausalLM.model`` 是文本塔、``lm_head`` 在顶层。映射是纯字符串操作，
   但漏掉一条前缀就会让某个张量悄悄保留随机初始化值——所以落不到的键和没被喂
   的槽位都必须报出来。
2. **专家切片**：``gate_up_proj`` / ``down_proj`` 是 3D 融合张量，EP 分片沿第 0 维
   切。切错轴形状仍然对（``[128, 1280, 2560]`` 对 ``[512, 2560, 640]`` 的第 0 维都
   切得动），所以这里按**参数名**决定切哪一维，不看形状。
3. **n-gram 分片拼接**：checkpoint 把那张 320001536 行的表切成 128 个
   ``shard_k.weight``，必须按 ``k`` 的顺序拼成一张。拼错顺序不会报错——哈希查到的
   是另一行，检索质量下降而已。常驻 host RAM 的路径不拼：:func:`load_host_ngram_table`
   保持 128 个映射视图，行号按整除落片，那 102.4 GB 从头到尾只有一份。

Module: ``coffin/models/qwen4exp``。族内的 I/O 边界：它 import ``config`` 和
``model``，但反过来不被它们 import。不 import ``transformers``。

Constraints:
    * 加载完必须**全量校验**：模型要的每个张量都拿到、拿到的每个张量都有归属、
      形状逐一相等。缺一条都会让某个参数停在 ``nn.Parameter`` 的初始值上，而
      ``normal_(0.02)`` 的随机值不会让任何数值变成 NaN——只会让答案错。
    * 大表（n-gram 95 GiB）不加载，只校验几何。见 ``stream_ngram``。
    * 这个模块不允许出现设备假设：源返回什么就装什么，转 dtype 与转设备由调用方
      通过 ``prepare`` 决定。
    * 这个模块的顶层 import 里不能出现 ``checkpoint`` / ``ngram``：前者要
      ``safetensors``、后者会顺着 ``proj`` 把 ``backends`` 拉进来，而 ``plan`` /
      ``verify`` 那条纯规划路径不该为一次不会发生的装载付这份代价。所以
      :func:`load_host_ngram_table` 在函数体内 import。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import torch

from models.qwen4exp.config import TextConfig

if TYPE_CHECKING:
    from models.qwen4exp.checkpoint import ShardIndex
    from models.qwen4exp.ngram import ShardedHostNGramTable

#: 多模态 checkpoint 里文本塔的前缀（``Qwen4ExpForConditionalGeneration`` 的布局）。
TEXT_PREFIXES = ("model.language_model.", "model.")

#: 引擎里文本塔的前缀：``CausalLM.model`` 是 TextModel。
ENGINE_PREFIX = "model."

#: 3D 融合专家张量：checkpoint 里第 0 维就是专家号，EP 分片沿它切。
EXPERT_TENSORS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")

#: n-gram 表在 checkpoint 里被切成这个数量的分片（``split_ngram_parts`` 的默认值）。
#: 分片名是 ``...ngram_embedding.shard_{k}.weight``，必须按 ``k`` 拼。
NGRAM_SHARD_MARKER = ".ngram_embedding.shard_"

#: MTP 子树在引擎侧的根前缀。
#:
#: checkpoint 与引擎用同一个名字（``mtp.``），因为 ``CausalLM.mtp`` 就挂在顶层；
#: 这里单独出成常量的理由是装载器要按它做「装不装」的判据，而那个判据出现在
#: 不止一处（``plan`` 的过滤器、``load_into`` 的账目），散成字面量迟早会有一处漏改。
MTP_PREFIX = "mtp."


class TensorSource(Protocol):
    """一个能按 checkpoint 名取张量的只读源。

    实现者负责"从哪读"（内存、safetensors、量化产物），本模块负责"怎么装"。
    """

    def keys(self) -> Iterable[str]:
        """列出源里所有可用的张量名（checkpoint 布局，带 ``model.`` 前缀）。"""

    def get(self, name: str) -> torch.Tensor:
        """取出一个张量。

        Args:
            name: checkpoint 里的完整名字。

        Returns:
            该张量。dtype 与设备由实现者决定。
        """


class DictSource:
    """内存字典源：测试与 fixture 用。

    它是 ``decoder_layer.pt`` 那 34 个张量能直接喂进模型的原因——单层 fixture 的
    ``weights`` 键是**层内相对名**（``linear_attn.in_proj_qkv.weight``），本类负责
    加上前缀，让它与 checkpoint 布局一致。
    """

    def __init__(self, tensors: dict[str, torch.Tensor], prefix: str = "") -> None:
        """包住一个字典。

        Args:
            tensors: 名字到张量的映射。
            prefix: 给每个名字加的前缀；单层 fixture 用 ``"model.layers.1."``。
        """
        self._tensors = {prefix + name: tensor for name, tensor in tensors.items()}

    def keys(self) -> Iterable[str]:
        """返回所有名字。"""
        return self._tensors.keys()

    def get(self, name: str) -> torch.Tensor:
        """按名取张量。

        Args:
            name: 加了前缀的完整名字。

        Returns:
            该张量。

        Raises:
            KeyError: 名字不在源里。
        """
        return self._tensors[name]


def engine_key(checkpoint_key: str) -> str | None:
    """把 checkpoint 的键名映射成引擎模型的键名。

    ``model.language_model.layers.0...`` -> ``model.layers.0...``；
    ``lm_head.weight`` 原样保留（它在 ``CausalLM`` 顶层）；
    ``mtp.*`` 原样保留（``CausalLM.mtp`` 子树，同样在顶层）；
    ``model.visual.*`` 不属于文本塔，返回 ``None``。

    前缀按**最长匹配**去掉：``model.language_model.`` 必须在 ``model.`` 之前试，
    否则会映射成 ``language_model.layers...``。

    ``mtp.*`` 原样返回是必须的：checkpoint 里就叫 ``mtp.``，而引擎侧 ``CausalLM.mtp``
    的子树前缀也正是 ``mtp.``。加 ``model.`` 会让它落进 ``TextModel`` 的子树，而
    它不在那里（``TextModel`` 只有 ``embed_tokens`` / ``layers`` / ``rotary_emb`` /
    ``hyper_connection_mixer``）。这个映射本身不知道模型有没有建 MTP——「要不要装」
    由 :func:`plan` 的 ``with_mtp`` 决定。

    Args:
        checkpoint_key: checkpoint 里的完整键名。

    Returns:
        引擎侧键名，或 ``None`` 表示这个张量不由文本塔持有。

    Raises:
        ValueError: 键名带 n-gram 分片后缀。分片必须在 :func:`plan` 里先按几何
            合并成一张表，单条拼接没有意义。
    """
    if NGRAM_SHARD_MARKER in checkpoint_key:
        raise ValueError(
            f"{checkpoint_key} is an n-gram shard; aggregate the shards before mapping.")
    if checkpoint_key.startswith("model.visual."):
        return None
    if checkpoint_key.startswith("mtp."):
        return checkpoint_key
    if checkpoint_key.startswith("model.language_model."):
        return ENGINE_PREFIX + checkpoint_key[len("model.language_model."):]
    if checkpoint_key.startswith("model."):
        return checkpoint_key + ""
    return checkpoint_key


@dataclass
class LoadPlan:
    """一次加载的完整账目：装什么、跳过什么、切几片。

    Attributes:
        assignments: 引擎参数名 -> checkpoint 名（或 n-gram 聚合键）。
        experts: 引擎参数名 -> 切片的全局专家号列表；``None`` 表示不切。
        skipped: 源里有、但文本塔不认的键（``mtp.*``、视觉塔……），只记录。
        ngram: 引擎参数名 -> 分片组，每项是 ``(split 后张量名列表, 行数)``。
    """

    assignments: dict[str, str] = field(default_factory=dict)
    experts: dict[str, Sequence[int] | None] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    ngram: dict[str, list[tuple[list[str], int]]] = field(default_factory=dict)

    def total(self) -> int:
        """这次计划要装的张量数。"""
        return len(self.assignments) + len(self.ngram)


def _ngram_groups(keys: Iterable[str]) -> dict[str, list[tuple[str, int]]]:
    """把 ``...ngram_embedding.shard_{k}.weight`` 按前缀分组并按 k 排序。

    Args:
        keys: 源里所有键名。

    Returns:
        ``{前缀: [(shard_key, k), ...]}``，每组内按 ``k`` 升序。
    """
    groups: dict[str, list[tuple[str, int]]] = {}
    for key in keys:
        index = key.find(NGRAM_SHARD_MARKER)
        if index < 0:
            continue
        stem = key[:index]
        rest = key[index + len(NGRAM_SHARD_MARKER):]
        digits = rest.split(".", 1)[0]
        if not digits.isdigit():
            continue
        groups.setdefault(stem, []).append((key, int(digits)))
    for items in groups.values():
        items.sort(key=lambda item: item[1])
    return groups


def plan(source: TensorSource, config: TextConfig,
         local_experts: Sequence[int] | None = None,
         with_lm_head: bool = True,
         subtree: str | None = None,
         max_layers: int | None = None,
         skip_experts: bool = False,
         with_mtp: bool = False) -> LoadPlan:
    """算出每个引擎参数该从源里取哪个张量。

    纯规划，不读张量内容——所以本机（没有 safetensors、放不下真实权重）也能验证
    映射与切片规则对不对。

    Args:
        source: 张量源。
        config: 文本配置。
        local_experts: EP 分片时本 rank 持有的全局专家号；``None`` 表示全量。
        with_lm_head: 是否装 ``lm_head``。tied 权重的 checkpoint 里没有这个张量。
        subtree: 只规划这个前缀下的参数，比如 ``"model.layers.1."``。装单层或只装
            末端 mixer 时必须给，否则会拿全模型的账目去核对单层的 ``state_dict``。
        max_layers: 只规划前 N 层。裁层跑通时（比如先装 4 层验装载与形状）源里
            仍有 48 层，不限制会让规划范围大过模型，校验报"计划张量不是模型参数"。
        skip_experts: 跳过专家栈。量化路径下模型里的专家是 ``QWeightMoE`` 而不
            是 ``nn.Parameter``，bf16 的那两个张量根本不存在，装它只会白读 60 GB。
        with_mtp: 是否规划 ``mtp.*``。默认 ``False``：主模型不建 MTP 头时那 31 个
            张量无处安放，规划进来会让校验报「计划张量不是模型参数」。只有
            ``CausalLM(with_mtp=True)`` 才传 ``True``。

    Returns:
        该装什么、切什么、跳过什么的账目。

    Raises:
        ValueError: 同一个引擎参数被两个 checkpoint 张量映射到。名字冲突说明前缀
            表有歧义，静默取后者会让某层悄悄用上别的层的权重。
    """
    result = LoadPlan()
    local = None if local_experts is None else list(local_experts)
    ngram_groups = _ngram_groups(source.keys())
    seen: dict[str, str] = {}

    def wanted(target: str) -> bool:
        """这个引擎参数是否在本次规划范围内。

        四条过滤按代价从低到高排：先按层号砍掉裁层剩下的层（省掉最多），再砍
        专家栈（量化路径下模型里没有这些参数），再砍 MTP 子树（主模型不建时那 31
        个张量无处安放），最后按 ``subtree`` 收窄到单层。顺序不影响结果，只影响
        每次调用少做几次字符串比较。

        Args:
            target: 引擎侧的参数名。

        Returns:
            是否要装它。
        """
        if max_layers is not None:
            # 层号从 ``model.layers.<n>.`` 里取；非层参数（嵌入、末端 mixer、
            # lm_head）总是要。MTP 层不走这条判据：它的层号是 48，比任何
            # ``max_layers`` 都大，但那不代表「裁掉」——它是独立子树。
            marker = "model.layers."
            if marker in target:
                rest = target.split(marker, 1)[1]
                digits = rest.split(".", 1)[0]
                if digits.isdigit() and int(digits) >= max_layers:
                    return False
        if skip_experts and any(target.endswith(marker) for marker in EXPERT_TENSORS):
            return False
        if not with_mtp and target.startswith(MTP_PREFIX):
            return False
        if subtree is not None and not target.startswith(subtree):
            return False
        if not with_lm_head and target == "lm_head.weight":
            return False
        return True

    for key in source.keys():
        if NGRAM_SHARD_MARKER in key:
            continue
        target = engine_key(key)
        if target is None or not wanted(target):
            result.skipped.append(key)
            continue
        if target in seen:
            raise ValueError(
                f"both {seen[target]} and {key} map to engine parameter {target}")
        seen[target] = key
        result.assignments[target] = key
        sharded = any(target.endswith(marker) for marker in EXPERT_TENSORS)
        result.experts[target] = local if sharded else None

    for stem, shards in ngram_groups.items():
        target = engine_key(stem + ".weight")
        if target is None or not wanted(target):
            result.skipped.extend(item[0] for item in shards)
            continue
        result.ngram[target] = [(item[0], item[1]) for item in shards]

    return result


def verify(plan_result: LoadPlan, state_dict: dict[str, torch.Tensor],
           subtree: str | None = None, skip_experts: bool = False,
           provided: frozenset[str] = frozenset()) -> list[str]:
    """核对计划覆盖了模型的每一个参数。

    流式模式下 n-gram 表不是模型参数（它由调用方按分片传入），所以账目里的
    n-gram 键不参与键名比较，只由 :func:`load_into` 用几何对账。

    Args:
        plan_result: :func:`plan` 的结果。
        state_dict: 目标模型的 ``state_dict``（可以用 meta 设备构造，零内存）。
        subtree: 只核对这个前缀下的参数；``None`` 表示整个模型。
        skip_experts: 不要求专家栈有源张量（量化路径）。
        provided: 由量化产物供货、因而**既不进 state_dict 也不该进计划**的参数名，
            见 :func:`quantized_param_keys`。它们两头都要排除：留在 ``missing`` 里会
            报「模型参数没有源张量」，留在 ``extra`` 里会报「计划张量不是模型参数」。

    Returns:
        问题描述列表；空列表表示全部对上。调用方把它当断言用。

    Raises:
        ValueError: 目标里出现了计划外的参数名（映射表写了一种不存在的张量）。
    """
    problems: list[str] = []
    planned = set(plan_result.assignments) - set(provided)
    expected = {key for key in state_dict
                if subtree is None or key.startswith(subtree)}
    # n-gram 表走 ``plan_result.ngram`` 单独一条路（由 128 个分片拼出来），所以不在
    # ``assignments`` 里；但它在模型里**仍然是参数**，于是会被算进 ``missing``。
    # 单层验收就是在这里报"模型参数没有源张量"的，而那个参数的源其实就在 ngram
    # 账目里。排除掉它，让两条路径各自核对：普通张量比键名，n-gram 比拼出的形状。
    stitched = set(plan_result.ngram)
    missing = sorted(expected - planned - stitched)
    # 量化路径下 ``skip_experts`` 让专家栈不进计划，而模型里那两个参数也被
    # ``set_quantized`` 删掉了，所以这里通常已经对得上。留着这条过滤是为了让
    # "先装载、后挂量化权重"的顺序也能通过——那时参数还在。
    if skip_experts:
        missing = [key for key in missing
                   if not any(key.endswith(marker) for marker in EXPERT_TENSORS)]
    if missing:
        problems.append(
            f"{len(missing)} model parameters have no source tensor, e.g. {missing[:5]}")
    extra = sorted(planned - set(state_dict))
    if extra:
        raise ValueError(
            f"{len(extra)} planned tensors are not model parameters, e.g. {extra[:5]}")
    return problems


def quantized_param_keys(model: torch.nn.Module) -> frozenset[str]:
    """列出由量化权重提供的参数名

    量化路径下 ``proj.Proj`` / ``proj.QuantizedEmbedding`` 的 bf16 占位权重在模型
    构造时就被释放（``release_quantized_placeholders``），于是它们既不在
    ``state_dict`` 里，也不该出现在按源张量规划出来的计划里：源那边读到的是
    ``QWeight``，``copy_`` 装不进去，而真正的挂载由 ``set_quantized`` 完成。

    为什么选这条路，而不是「保留同形状的 meta 参数、量化后再置 None」：``to_empty``
    是 ``empty_like`` 每个 meta 参数，它不看这个参数之后会不会被删，于是 48 层稠密
    投影的 9 GiB 会先被实化再扔掉。``moe.Experts`` 已经在同一个坑里 OOM 过一次
    ，所以这次直接让键从计划里消失。

    Args:
        model: 已构造完成的模型。

    Returns:
        参数名集合，形如 ``{"model.layers.0.linear_attn.in_proj_qkv.weight"}``。只含
        明确声明 ``owns_quantized_weight`` 的模块；非量化模型上为空集。
    """
    keys: set[str] = set()
    for name, module in model.named_modules():
        if not getattr(module, "owns_quantized_weight", False):
            continue
        prefix = f"{name}." if name else ""
        keys.add(prefix + "weight")
    return frozenset(keys)


def slice_experts(tensor: torch.Tensor, local_experts: Sequence[int] | None,
                  total_experts: int) -> torch.Tensor:
    """按全局专家号切出本 rank 的那几行。

    沿第 0 维切，因为 ``gate_up_proj`` / ``down_proj`` 的第 0 维是专家号。
    换一个轴切出来的形状往往仍然合法（三个维度都大于 128），这正是它危险的地方：
    切错轴不会报错，只会让每个专家用上别的专家的权重。

    Args:
        tensor: 3D 专家张量，``[num_experts, ...]``。
        local_experts: 要保留的全局专家号；``None`` 表示全量。
        total_experts: 全局专家总数，用来校验。

    Returns:
        切好的张量；``local_experts`` 为 ``None`` 时原样返回。

    Raises:
        ValueError: 张量第 0 维不是 ``total_experts``，或 ``local_experts`` 越界 /
            未排序（未排序时切出来的顺序与路由的全局号对不上）。
    """
    if local_experts is None:
        return tensor
    if tensor.shape[0] != total_experts:
        raise ValueError(
            f"expert tensor has {tensor.shape[0]} rows, config says {total_experts}")
    indices = list(local_experts)
    if indices != sorted(indices):
        raise ValueError("local_experts must be ascending: routing maps global ids "
                         "to this order positionally")
    if indices[0] < 0 or indices[-1] >= total_experts:
        raise ValueError(f"local_experts out of range: {indices[:3]}...")
    # 索引必须跟着张量走。``StreamingSource(device=...)`` 读出来的张量在卡上，
    # 而 ``torch.tensor(indices)`` 默认落在 CPU，``index_select`` 会报"张量在两个
    # 设备上"——这一步就是 GPU 装载时最先撞到的那个错。
    index = torch.tensor(indices, dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, index)


def slice_expert_span(tensor: torch.Tensor, span: tuple[int, int],
                      total_intermediate: int) -> torch.Tensor:
    """沿专家栈的 intermediate 轴切出本 rank 那一段（TP 分片）。

    与 :func:`slice_experts` 的 EP 分片是**正交**的两件事：EP 沿第 0 维切专家号，
    这里沿中间维度切每个专家的宽度，四个 rank 加起来才是完整的专家。

    ``gate_up`` 是 ``[E, 2*I, H]``，前 ``I`` 行是 gate、后 ``I`` 行是 up；切片必须
    在两半里**同位置**各切一段再拼回来（``[gate_span | up_span]``），否则
    ``up_gate.chunk(2, dim=-1)`` 会把 gate 的后半当成 up 的前半——形状全对，结果全错。
    ``down`` 是 ``[E, H, I]``，中间维度就是 K，直接切第 2 维。

    Args:
        tensor: 融合专家栈，``[E, 2*I, H]`` 或 ``[E, H, I]``。
        span: ``(lo, hi)``，本 rank 负责的 intermediate 行区间，左闭右开。
        total_intermediate: ``config.moe_intermediate_size``，用来分辨两种形状。

    Returns:
        切好并 ``contiguous`` 的栈；``gate_up`` 的宽度是 ``2*(hi-lo)``。

    Raises:
        ValueError: 不是三维、两种形状都不匹配，或 ``span`` 越界 / 为空。
    """
    if tensor.dim() != 3:
        raise ValueError(f"专家栈必须是三维，收到 {tuple(tensor.shape)}")
    lo, hi = int(span[0]), int(span[1])
    if lo < 0 or hi <= lo or hi > total_intermediate:
        raise ValueError(
            f"expert span {span} 越界：intermediate 是 {total_intermediate}")
    n, k = int(tensor.shape[1]), int(tensor.shape[2])
    if n == 2 * total_intermediate:
        gate = tensor[:, lo:hi, :]
        up = tensor[:, total_intermediate + lo:total_intermediate + hi, :]
        return torch.cat([gate, up], dim=1).contiguous()
    if k == total_intermediate:
        return tensor[:, :, lo:hi].contiguous()
    raise ValueError(
        f"专家栈 {tuple(tensor.shape)} 既不是 gate_up（N={2 * total_intermediate}）"
        f"也不是 down（K={total_intermediate}）")


def load_into(model: torch.nn.Module, source: TensorSource, config: TextConfig,
              local_experts: Sequence[int] | None = None,
              prepare: callable | None = None,
              with_lm_head: bool = True,
              subtree: str | None = None,
              max_layers: int | None = None,
              skip_experts: bool = False,
              with_mtp: bool = False) -> dict:
    """把源里的张量装进模型，并返回加载账目。

    Args:
        model: 目标模型（``CausalLM`` 或单层 ``DecoderLayer`` 的有前缀版本）。
        source: 张量源。
        config: 文本配置。
        local_experts: EP 分片时本 rank 持有的全局专家号。
        prepare: 每个张量装载前的变换，``(name, tensor) -> tensor``，用来统一
            dtype / 设备；``None`` 表示原样装。
        with_lm_head: 是否装 ``lm_head``。
        subtree: 只装这个前缀下的参数，比如 ``"model.layers.1."``。装单层时必须
            给，否则会拿全模型的账目去核对单层的 ``state_dict``。
        max_layers: 只装前 N 层；裁层跑通时用，见 :func:`plan`。
        skip_experts: 不装专家栈；量化路径下见 :func:`plan`。
        with_mtp: 是否装 ``mtp.*``；见 :func:`plan`。模型必须是用
            ``CausalLM(with_mtp=True)`` 建的，否则校验会报「计划张量不是模型参数」。

    Returns:
        一个字典，含 ``loaded`` / ``skipped`` / ``ngram`` / ``quantized`` 四个计数，
        便于在日志里核对"装了多少个"。``quantized`` 是本次被摘出计划的参数个数，见
        :func:`quantized_param_keys`。张量本身不进返回值，它们已经进了模型。

    Raises:
        KeyError: 源里缺模型需要的张量。
        ValueError: 形状不符、映射冲突，或计划外的参数名。
    """
    plan_result = plan(source, config, local_experts, with_lm_head, subtree=subtree,
                       max_layers=max_layers, skip_experts=skip_experts,
                       with_mtp=with_mtp)
    # 量化路径下稠密投影没有 bf16 参数可以 ``copy_``，它们的源张量是 ``QWeight``，
    # 由调用方在装载完成之后交给 ``proj.set_quantized``。这一条必须在 ``verify``
    # 之前算出来：计划里留着这些键，两边都会报错（模型侧说没有源，计划侧说不是参数）。
    provided = quantized_param_keys(model)
    if provided:
        if subtree is not None:
            provided = frozenset(key for key in provided if key.startswith(subtree))
        plan_result.assignments = {name: key for name, key
                                   in plan_result.assignments.items()
                                   if name not in provided}
    target_state = model.state_dict()
    problems = verify(plan_result, target_state, subtree=subtree,
                      skip_experts=skip_experts, provided=provided)
    if problems:
        raise KeyError("; ".join(problems))

    loaded = 0
    with torch.no_grad():
        for name, checkpoint_key in plan_result.assignments.items():
            tensor = source.get(checkpoint_key)
            # 先切专家再比形状：源里是**全局**的 3D 融合张量，模型里只有本 rank
            # 那几行，反过来比会把一份正确的分片判成形状不符。
            local = plan_result.experts.get(name)
            if local is not None:
                tensor = slice_experts(tensor, local, config.num_experts)
            expected = target_state[name].shape
            if tuple(tensor.shape) != tuple(expected):
                raise ValueError(
                    f"{name}: source shape {tuple(tensor.shape)} != model shape "
                    f"{tuple(expected)}")
            if prepare is not None:
                tensor = prepare(name, tensor)
            target_state[name].copy_(tensor.to(target_state[name].dtype))
            loaded += 1

        for name, shards in plan_result.ngram.items():
            # ``stream_ngram=True`` 时模型里**没有**这个参数（表由调用方按分片传入，
            # 102 GB 不该进显存也不该进 host 内存），而规划阶段仍然会在源里看到那
            # 128 个分片。不跳过就会一块块往卡上搬，直到 OOM——实测报在
            # ``Tried to allocate 764.00 MiB``，而真正的原因是这里根本不该读。
            if name not in target_state:
                continue
            table = _gather_ngram(source, shards)
            expected = target_state[name].shape
            if tuple(table.shape) != tuple(expected):
                raise ValueError(
                    f"{name}: stitched {tuple(table.shape)} != model {tuple(expected)}")
            if prepare is not None:
                table = prepare(name, table)
            target_state[name].copy_(table.to(target_state[name].dtype))
            loaded += 1

    return {"loaded": loaded, "skipped": len(plan_result.skipped),
            "ngram": len(plan_result.ngram), "experts": local_experts,
            "quantized": len(provided)}


def _quantize_moe_stack(w: torch.Tensor, scale: torch.Tensor | None = None) -> "QWeightMoE":
    """把 ``[E, N, K]`` 的专家栈量化成 int8 加逐行 scale。

    逐专家做而不是一次做整栈：整栈的 fp32 中量是 ``E * N * K * 4``（256 专家、1024
    输出行、2048 深度是 8 GiB），一张 32 GiB 卡装完权重之后已经没有这块地方；逐专家
    的临时量只是 ``N * K * 4``（8 MiB）。

    Args:
        w: 融合的专家栈，``[E, N, K]``，任意浮点 dtype，必须在目标设备上。
        scale: 逐行量化因子的外部版本 ``[E, N]``，已除过 127。``None`` 表示按
            ``w`` 自己的每行 absmax 算。TP 切 K 轴时必须由调用方给 —— 切片后的
            行变窄，逐行 absmax 跟着变，量化值就不再与单卡那份一致了。

    Returns:
        :class:`~int8_weights.QWeightMoE`；布局就是盘上那份 ``nk``，不再转置。

    Raises:
        ValueError: 不是三维张量。二维专家栈会被当成「每个专家只有一行」量化掉，
            形状照样合法、每个专家都用错权重。
    """
    from int8_weights import QWeightMoE

    if w.dim() != 3:
        raise ValueError(f"专家栈必须是 [E, N, K]，收到 {tuple(w.shape)}")
    experts, n, k = w.shape
    wq = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    scale_out = torch.empty((experts, n), dtype=torch.float32, device=w.device)
    for e in range(experts):
        wf = w[e].float()
        s = (wf.abs().amax(-1).clamp_min(1e-8) / 127.0
             if scale is None else scale[e].to(w.device))
        wq[e] = (wf / s[:, None]).round().clamp_(-127, 127).to(torch.int8)
        scale_out[e] = s
    return QWeightMoE(wq, scale_out, k=int(k))


def attach_quantized(model: torch.nn.Module, source: TensorSource, config: TextConfig,
                     local_experts: Sequence[int] | None = None,
                     max_layers: int | None = None,
                     with_lm_head: bool = True,
                     with_mtp: bool = False,
                     expert_span: tuple[int, int] | None = None) -> dict:
    """把源里的 bf16 权重量化成 int8 并挂到已经释放占位的模块上。

    这是 ``quant=True`` 那条路的第二步：第一步是 :func:`load_into`，它按
    :func:`quantized_param_keys` 把「由量化权重供货」的键从计划里摘掉、装完其余参数；
    这里再按同一份计划把这些键的源张量量化后交给 ``set_quantized``。两步用**同一个**
    :func:`plan`，所以「装 bf16 的参数」与「量化挂载的参数」不会出现两套口径。

    Args:
        model: 用 ``quantized=True`` 建出来的模型（``CausalLM`` 或带前缀的单层）。
        source: 张量源；bf16 checkpoint 与 int8 产物都行，量化在这里现做。
        config: 文本配置，专家数与层数从它取。
        local_experts: EP 分片时本 rank 持有的全局专家号；专家栈按它切。
        max_layers: 只挂前 N 层；裁层跑通时与 :func:`load_into` 保持一致。
        with_lm_head: 是否挂 ``lm_head``；与 :func:`load_into` 保持一致。
        with_mtp: 是否挂 ``mtp.*``；与 :func:`load_into` 保持一致。
        expert_span: TP 分片时本 rank 的 intermediate 区间，见
            :func:`slice_expert_span`；``None`` 表示每个专家全量持有。量化发生在切片
            **之后**，所以每张卡只量化自己那 ``I/world`` 列，盘上也不需要另一份产物。

    Returns:
        ``{"dense_int8": n, "moe_int8": n}``，挂上的稠密投影数与专家栈数，供启动日志
        核对「该量的都量了」。

    Raises:
        ValueError: 模型不是量化建的（没有模块声明 ``owns_quantized_weight``），
            或者专家栈不是三维。
        KeyError: 某个量化模块在计划里找不到源张量——说明规划口径与建模型时的口径
            不一致，此时静默跳过会让那个投影在前向里报「没有权重」。
    """
    from int8_weights import QWeight

    provided = quantized_param_keys(model)
    if not provided:
        raise ValueError(
            "attach_quantized 只用于 quantized=True 建出来的模型：没有任何模块声明 "
            "owns_quantized_weight，说明 bf16 占位还在，再挂一份 int8 权重等于让显存"
            "里同时留两份。")
    plan_result = plan(source, config, local_experts, with_lm_head=with_lm_head,
                       max_layers=max_layers, with_mtp=with_mtp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mparams = list(model.parameters())
    if mparams:
        device = mparams[0].device

    dense = 0
    for name in provided:
        checkpoint_key = plan_result.assignments.get(name)
        if checkpoint_key is None:
            raise KeyError(
                f"{name} 在源里没有对应张量；量化路径下每一个已释放的占位都必须有"
                f"供货，缺一个就会在第一次前向时变成「没有权重」。")
        module = model.get_submodule(name[:-len(".weight")])
        w = source.get(checkpoint_key).to(device=device, dtype=torch.bfloat16)
        module.set_quantized(QWeight.quantize(w))
        del w
        dense += 1

    stacks: dict[str, dict[str, str]] = {}
    for target, checkpoint_key in plan_result.assignments.items():
        if target.endswith(EXPERT_TENSORS[0]):
            stem = "gate_up_proj"
        elif target.endswith(EXPERT_TENSORS[1]):
            stem = "down_proj"
        else:
            continue
        stacks.setdefault(target.rsplit(".", 1)[0], {})[stem] = checkpoint_key

    moe = 0
    for prefix, keys in stacks.items():
        experts = model.get_submodule(prefix)
        quantized_stacks = {}
        for stem in ("gate_up_proj", "down_proj"):
            key = keys.get(stem)
            if key is None:
                raise KeyError(f"{prefix} 缺 {stem} 的源张量，专家栈只能成对挂载")
            w = source.get(key)
            w = slice_experts(w, plan_result.experts.get(f"{prefix}.{stem}"),
                              config.num_experts)
            pre_scale = None
            if expert_span is not None:
                if int(w.shape[2]) == config.moe_intermediate_size:
                    # down 沿 K 切：逐行 absmax 会随行变窄而变，先按完整行算好再切，
                    # 这样落盘的 int8 值与单卡逐位相同，TP 只改变求和顺序。逐专家
                    # 循环是为了不把整栈 fp32（1 GiB）摊在显存/内存上。
                    pre_scale = torch.empty((w.shape[0], w.shape[1]),
                                            dtype=torch.float32)
                    for e in range(w.shape[0]):
                        pre_scale[e] = (w[e].float().abs().amax(-1).clamp_min(1e-8)
                                        / 127.0)
                # 先切再上卡：一张卡只需要自己那 I/world 列的 bf16，别的 rank 的
                # 那几列连读都不读。反过来的话 8 层的 bf16 专家栈是 6.4 GiB，
                # 四卡各搬一份完整的，等于白花三份带宽。
                w = slice_expert_span(w, expert_span, config.moe_intermediate_size)
            w = w.to(device=device, dtype=torch.bfloat16)
            quantized_stacks[stem] = _quantize_moe_stack(w, pre_scale)
            del w
        experts.set_quantized(quantized_stacks["gate_up_proj"],
                              quantized_stacks["down_proj"])
        moe += 1

    return {"dense_int8": dense, "moe_int8": moe}



def _gather_ngram(source: TensorSource,
                  shards: list[tuple[str, int]]) -> torch.Tensor:
    """按 ``k`` 顺序把 n-gram 分片拼成一张表。

    Args:
        source: 张量源。
        shards: ``[(key, k), ...]``，已按 k 升序。

    Returns:
        拼好的 ``[total_rows, width]``。

    Raises:
        ValueError: 分片的 k 不连续从 0 开始（缺一片会静默错位整张表），或宽度
            不一致。
    """
    expected_index = 0
    parts: list[torch.Tensor] = []
    width = None
    for key, index in shards:
        if index != expected_index:
            raise ValueError(
                f"n-gram shards are not contiguous from 0: expected index "
                f"{expected_index}, got {index} ({key})")
        expected_index += 1
        part = source.get(key)
        if width is None:
            width = part.shape[1]
        elif part.shape[1] != width:
            raise ValueError(f"{key}: shard width {part.shape[1]} != {width}")
        parts.append(part)
    if not parts:
        raise ValueError("no n-gram shards to stitch")
    return torch.cat(parts, dim=0)


def load_host_ngram_table(model_dir: str | Path, config: TextConfig,
                          device: torch.device | str = "cpu",
                          pin_memory: bool = True,
                          index: ShardIndex | None = None,
                          opener: Callable[..., Any] | None = None
                          ) -> ShardedHostNGramTable:
    """把 PLE 的 n-gram 表按 checkpoint 的 128 个分片装进 host RAM，**不复制、不拼表**。

    为什么保持分片而不是 ``torch.cat`` 成一张：拼表要多占一份 102.4 GB 的匿名页，
    启动还要多走一遍 102 GB 的 ``memcpy``（分钟级），而这张表一步只被读到几十行。
    分片视图由 ``safetensors`` 的文件映射提供，占的是 page cache，不是常驻匿名页。

    几何按 checkpoint 自己的层号反推：分片名里带着 PLE 在第几层，用它算
    ``ple_layer_index`` 才能得到与模型一致的行数——``ple_layer_index`` 参与头偏移，
    用 0 去算别的层会得到另一组质数、另一个总行数。

    Args:
        model_dir: 权重目录（含 ``*.safetensors``）。
        config: 文本配置；表的总行数与宽度由它的 PLE 几何决定。
        device: 目标设备。表本身永远在 host 上，这只是后面按行取到哪去。
        pin_memory: 用锁页内存做中转，见 ``ngram.HostNGramTable``。
        index: 复用调用方已经建好的 header 索引，省掉重扫 131 个分片；``None``
            表示现建一份。多 rank 或多张表共用同一份索引时用它。
        opener: 打开分片的方式，``(名字, 路径)`` 列表 -> 视图集合；``None`` 用
            ``checkpoint.open_shard_tensors``（safetensors 的文件映射）。
            开发机上没有 ``safetensors``，测试靠它注入一个纯 torch 的读取器，
            装载与寻址走的仍然是下面这一条路径。

    Returns:
        分片视图拼成的表；行号 ``r`` 落在第 ``r // rows_per_shard`` 片的第
        ``r % rows_per_shard`` 行。

    Raises:
        ValueError: 找不到 n-gram 分片、分片号不连续、行数/宽度与配置不符，或那张
            表挂在非 PLE 层上。
        FileNotFoundError: 目录里没有 ``*.safetensors``。
        ImportError: 环境里没有 ``safetensors`` 且没给 ``opener``。
    """
    from models.qwen4exp import checkpoint
    from models.qwen4exp.ngram import NGramEmbedding, ShardedHostNGramTable

    # 这两个 import 放在函数体内：纯规划路径（`plan` / `verify`）不该为了它们把
    # safetensors 和 backends 拉进来，见文件头的 Constraints。
    if opener is None:
        opener = checkpoint.open_shard_tensors
    if index is None:
        index = checkpoint.build_index(model_dir)
    groups = _ngram_groups(index.locations.keys())
    if len(groups) != 1:
        raise ValueError(
            f"{model_dir} 里有 {len(groups)} 张 n-gram 表，预期的是一张"
            f"（{', '.join(sorted(groups)) or '没有'}）；多张表的行号空间互不相通。")
    stem, shards = next(iter(groups.items()))
    for expected, (_, shard_index) in enumerate(shards):
        if shard_index != expected:
            raise ValueError(
                f"n-gram 分片号不是从 0 开始的连续整数：缺第 {expected} 片"
                f"（已有 {[item[1] for item in shards][:5]}...）。少一片会让"
                "所有行号的整除映射整体错位。")
    engine_name = engine_key(stem + ".weight") or ""
    stem_prefix = ENGINE_PREFIX + "layers."
    if not engine_name.startswith(stem_prefix):
        raise ValueError(f"n-gram 表不在层栈里: {engine_name}；它必须以 layers.<n>. 开头。")
    layer_idx = int(engine_name[len(stem_prefix):].split(".", 1)[0])
    ple_layer_index = config.ple_layer_index(layer_idx)
    if ple_layer_index is None:
        raise ValueError(
            f"{engine_name} 挂在第 {layer_idx} 层上，而 config.ple_layer_ids="
            f"{config.ple_layer_ids} 里没有对应的 PLE 层。")
    geometry = NGramEmbedding(config, int(config.ple_embed_dim), layer_idx,
                              ple_layer_index, stream=True)

    mapped = opener([(key, index.locations[key]) for key, _ in shards])
    try:
        views = mapped.tensors
        rows_per_shard = int(views[0].shape[0])
        total_rows = rows_per_shard * len(views)
        # 128 × 2500012 必须恰好等于 320001536：行号用的是整除映射，行数对不上时
        # 每一片都会从错误的位置开始读，而形状完全合法。
        if total_rows != geometry.padded_vocab_size:
            raise ValueError(
                f"n-gram 分片共 {len(views)} × {rows_per_shard} = {total_rows} 行，"
                f"与配置算出的 {geometry.padded_vocab_size} 行不符"
                f"（每片应为 {geometry.padded_vocab_size // len(views)} 行）。")
        width = int(views[0].shape[1])
        if width != geometry.head_dim_per_ngram:
            raise ValueError(
                f"n-gram 分片每行 {width} 个元素，模型要的是 "
                f"{geometry.head_dim_per_ngram}。")
        table = ShardedHostNGramTable(views, device=device, pin_memory=pin_memory,
                                      mapped=mapped)
    except BaseException:
        mapped.close()
        raise
    return table


def read_config(model_dir: str | Path) -> dict:
    """读 checkpoint 目录里的 ``config.json``。

    Args:
        model_dir: 权重目录。

    Returns:
        解析后的顶层配置字典。
    """
    return json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))


def text_config_of(raw: dict) -> TextConfig:
    """从顶层配置里取出文本配置。

    Args:
        raw: :func:`read_config` 的返回值。

    Returns:
        校验完成的 ``TextConfig``。
    """
    return TextConfig.from_dict(raw.get("text_config", raw))


@dataclass
class LoadReport:
    """加载结果的摘要，给日志和测试断言用。

    Attributes:
        loaded: 装进去的参数量。
        skipped: 源里有但没装的键数（``mtp.*``、视觉塔）。
        ngram: 拼起来的 n-gram 表数量。
        experts: 本 rank 的专家号；``None`` 表示全量。
    """

    loaded: int
    skipped: int
    ngram: int
    experts: Sequence[int] | None = None

    def as_dict(self) -> dict:
        """转成可以直接 ``json.dumps`` 的字典。

        Returns:
            四个字段的普通字典。
        """
        return {"loaded": self.loaded, "skipped": self.skipped,
                "ngram": self.ngram,
                "experts": None if self.experts is None else list(self.experts)}


def iter_checkpoint_keys(model_dir: str | Path) -> Iterator[str]:
    """只读 header，列出 checkpoint 里所有张量名。

    用 ``safetensors`` 的 header 解析，不打开数据段——360 GB 的目录也能秒级列完。
    没装 ``safetensors`` 时抛 ``ImportError``，调用方据此跳过需要真实 checkpoint
    的路径（本机就是这样）。

    Args:
        model_dir: 权重目录。

    Returns:
        键名迭代器。

    Raises:
        ImportError: 环境里没有 ``safetensors``。
    """
    from safetensors import safe_open

    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(path), "pt") as handle:
            yield from handle.keys()


__all__ = [
    "DictSource",
    "ENGINE_PREFIX",
    "EXPERT_TENSORS",
    "LoadPlan",
    "LoadReport",
    "NGRAM_SHARD_MARKER",
    "TEXT_PREFIXES",
    "TensorSource",
    "engine_key",
    "iter_checkpoint_keys",
    "load_host_ngram_table",
    "load_into",
    "plan",
    "read_config",
    "slice_experts",
    "text_config_of",
    "verify",
]
