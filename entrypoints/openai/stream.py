"""推理段与工具调用的增量流解析器。

Module: ``coffin.serving``。这两个解析器把引擎的原始 token 流转成 OpenAI 兼容
的 delta，全程不碰模型，也不碰 HTTP 传输层。

Constraints:
    * 增量解析：每个 ``push`` 只扫新追加的文本，整体代价是 O(tokens)，绝不
      重扫整段回答。
    * 流式与非流式两条路径产出的 ``arguments`` 必须是同一个字符串，否则
      客户端在同一次调用的两种模式之间切换会看到不同的参数。
    * 工具调用只从*答案*段解析，推理段不算。模型在思考里写「我应该调用
      ``get_weather``」是最常见的形状，把它当成真调用会让客户端执行一个模型
      最终并没有选择的工具。
    * 标记由 :mod:`utils.chat_protocol` 提供，默认值只是后备：引擎在流式
      ``start`` 行里带下 checkpoint 模板用的那一份。
"""

from __future__ import annotations

import json
import re
import uuid

from utils import chat_protocol
from utils.tool_xml import parse_block as parse_xml_block

#: 兼容旧引用：工具调用开标记的后备值。
TOOL_OPEN = chat_protocol.DEFAULT_MARKERS["tool_open"]

#: 会被当成「可能长出 JSON 字面量」的首字符；没有 schema 时靠它决定取值要不要
#: 扣到最后一起发。
_JSON_LITERAL_HEAD = "-0123456789tfn{["
_SHORT_ESCAPE = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


class AnswerFilter:
    """把原始流切成（推理, 内容, 工具段）三种增量。

    这里处理三件事，对思考型模型都是承重的：

    * 推理段——思考开在 *prompt* 里时会先出现 ``<think>``，生成的文本因此从
      推理段内部开始。推理边产生边以 ``reasoning_content`` 增量发出，
      ``content`` 要等闭合标签之后才开始。把它丢掉或者压到最后再补，正是
      agent 界面思考面板空白的原因。
    * 模型自己写的 ``<think>``——裸 prompt 或老模板下，开标签不在 prompt 里而是
      由模型生成，还可能出现在一小段答案之后。漏掉这条，整段内心独白会带着标签
      落进 ``content``。
    * ``<tool_call>`` 标记——一旦出现，内容输出停止，调用改以结构化字段交付；
      不完整的标记会被扣住以免泄漏，``finish`` 在流末尾放行这段尾巴。

    第三条返回值是给工具解析器的：它是「答案段」的原文，含调用标记、不含推理段。
    两个解析器跑在同一段流上，但必须看到不同的切片，否则思考里的假调用会被执行。

    刻意做成增量：每个 ``push`` 只扫新追加的文本，所以过滤器是 O(tokens)
    而不是每次重扫整段回答。
    """

    def __init__(self, prompt_opens_think: bool, markers=None) -> None:
        """为一次回复建一个过滤器。

        Args:
            prompt_opens_think: 渲染后的 prompt 是否已经在未闭合的 ``<think>``
                内部结束，这个信息由引擎在 ``start`` 行里给出。为否时，整段
                回答从第一个 token 起都是答案段。
            markers: 标记表；``None`` 用这一族的后备值。
        """
        self.raw = ""
        self.markers = chat_protocol.markers_from(markers)
        self.in_reasoning = bool(prompt_opens_think)
        self.r_pos = 0               # 已发出的推理文本长度
        self.c_pos = 0               # 已发出的内容文本长度
        self.t_pos = 0               # 已交给工具解析器的文本长度
        self.done_tools = False

    def _reasoning_until_close(self) -> str:
        """推理段的下一个增量，在闭合标记处停下。

        Returns:
            现在可以安全发出的推理文本。闭合标记还不完整时先扣住那一截尾巴，
            否则半个标记会漏进 ``reasoning_content``。
        """
        close = self.markers["think_close"]
        i = self.raw.find(close, self.r_pos)
        if i >= 0:
            out = self.raw[self.r_pos:i]
            self.r_pos = i + len(close)
            self.in_reasoning = False
            # 答案段从闭合标记之后开始；两个游标一起挪，工具解析器才不会拿到
            # 刚才那段推理。
            self.c_pos = self.r_pos
            self.t_pos = self.r_pos
            return out
        safe = len(self.raw) - (len(close) - 1)
        if safe <= self.r_pos:
            return ""
        out = self.raw[self.r_pos:safe]
        self.r_pos = safe
        return out

    def _content(self) -> str:
        """下一个内容增量，同时扣住可能是半个标记的尾巴。

        Returns:
            现在可以安全发出的内容文本。尾巴仍可能长成完整标记时返回空——先
            发出去、后来才发现，就会把标记文本漏进回答里。
        """
        if self.done_tools or self.in_reasoning:
            return ""
        mk = self.markers
        open_tags = (mk["tool_open"], mk["think_open"])
        while True:
            body = self.raw[self.c_pos:]
            found = []
            for tag in open_tags:
                k = body.find(tag)
                if k >= 0:
                    found.append((k, tag))
            if found:
                k, tag = min(found, key=lambda c: c[0])
                if tag == mk["tool_open"]:
                    self.done_tools = True
                    out = body[:k]
                    self.c_pos += k
                    return out
                # 模型在答案中途自己打开了思考段：先交出它前面的答案，再切回推理。
                out = body[:k]
                self.c_pos += k + len(tag)
                self.r_pos = self.c_pos
                self.t_pos = self.c_pos
                self.in_reasoning = True
                return out
            keep = max(len(t) for t in open_tags) - 1     # 半个标记绝不发出
            if len(body) <= keep:
                return ""
            out = body[:len(body) - keep]
            self.c_pos += len(out)
            return out

    def push(self, piece: str) -> tuple[str, str, str]:
        """把一段流式片段拆成推理、内容和工具段三种增量。

        Args:
            piece: 引擎为一个 token 给出的增量文本。

        Returns:
            ``(reasoning_delta, content_delta, tool_delta)``。任一侧都可能为空；
            调用方只把非空的推理/内容作为 SSE delta 发出，``tool_delta`` 交给
            工具解析器，永远不进 ``content``。
        """
        self.raw += piece
        reasoning = self._reasoning_until_close() if self.in_reasoning else ""
        content = self._content()
        if self.in_reasoning:
            # 推理段还没结束：答案段一个字都还没开始，工具解析器也不该看到。
            tool = ""
        else:
            tool = self.raw[self.t_pos:]
            self.t_pos = len(self.raw)
        return reasoning, content, tool

    def finish(self, has_tools: bool) -> tuple[str, str, str]:
        """在流末尾把扣住的尾巴放出来。

        扣住内容的目的是让半个 ``<tool_call>`` 永远到不了客户端；流结束时必须
        放行，否则每个回答的最后几个字符都会丢。有工具调用时这段尾巴*就是*
        标记文本（已经以结构化字段交付过），直接丢弃。

        Args:
            has_tools: 引擎的最终回包是否带了已解析的工具调用。

        Returns:
            ``(reasoning_tail, content_tail, tool_tail)``；任一侧都可能为空。
        """
        reasoning = ""
        content = ""
        in_think = self.in_reasoning
        if in_think:                         # 推理段始终没有闭合
            reasoning = self.raw[self.r_pos:]
            self.r_pos = len(self.raw)
            self.in_reasoning = False
        else:
            body = self.raw[self.c_pos:]
            if has_tools or self.done_tools:
                # 调用标记之后是调用正文，已经以结构化字段交付过。被 truncation
                # 结束的调用也一样：那截正文绝不能回头当答案发出去。
                k = body.find(self.markers["tool_open"])
                body = body[:k] if k >= 0 else ""
            content = body
            self.c_pos += len(body)
        # 推理段没闭合时，那段文本全是推理，绝不能流到工具解析器里。
        tool = "" if in_think else self.raw[self.t_pos:]
        self.t_pos = len(self.raw)
        return reasoning, content, tool


def _json_escape(text: str) -> str:
    """按 ``json.dumps(ensure_ascii=False)`` 的方式转义一个片段。

    必须逐字节一致：客户端拼起来的片段得和非流式路径返回的是同一个字符串，
    否则客户端在同一个调用上退回非流式 JSON 时会看到两份不同的 arguments。

    Args:
        text: 工具调用标记里的原始取值文本。

    Returns:
        转义后的片段，不含外层引号。
    """
    out = []
    for ch in text:
        if ch == '"' or ch == "\\":
            out.append("\\" + ch)
        elif ch in _SHORT_ESCAPE:
            out.append(_SHORT_ESCAPE[ch])
        elif ord(ch) < 0x20:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
    return "".join(out)


class ToolStream:
    """把 Qwen 的 ``<tool_call>`` 标记边生成边转成 OpenAI 的 ``tool_calls`` 增量，
    形状与 vLLM 的流式工具解析器一致。

    引擎是逐 token 流出调用的，但如果只在末尾解析（本服务以前的做法），客户端
    要在整个调用结束之后才拿到一个很胖的 delta：长参数期间毫无进度，界面看起来
    像卡死。所以这里放的是 vLLM 每个 choice 各跑一份的同一台状态机：

    * 调用的第一个片段带 ``index``/``id``/``type``/``function.name``（``arguments``
      为空串），客户端因此能在参数存在之前就知道*要调哪个*工具；
    * ``function.arguments`` 分片到达——参数值是字符串时边生成边流；schema 声明
      了别的类型时整个取值扣到闭合标记再一次性发出（带类型：数字、true/false/null、
      嵌套 JSON），因为一个已经按字符串发出去的数字没法在半途反悔；
    * ``</tool_call>`` 用最后一个空的 ``arguments`` 片段收尾，下一个调用的
      ``index`` 加一。

    ``arguments`` 累加起来恰好等于 ``json.dumps(parsed_arguments)``——与非流式
    回复里携带的字符串完全相同——所以客户端两条路径都能用。

    缓冲区只追加，``pos`` 只向前越过已经定下来的文本，这才使得一个把标记切成
    两半的 token 仍然能正确解析：不完整的标记要等最后一个字符到齐才匹配。
    """

    def __init__(self, seed: str = "", max_calls: int | None = None,
                 markers=None, specs: dict[str, dict[str, str]] | None = None) -> None:
        """为一次回复建一个解析器。

        Args:
            seed: 在任何生成的片段之前先解析的文本。用来注入
                ``tool_choice: required`` 产生的强制开头——它在 prompt 里，
                不在生成文本里。
            max_calls: 发满这么多个调用后就停，用于
                ``parallel_tool_calls: false``。``None`` 表示全都发。
            markers: 标记表；``None`` 用这一族的后备值。
            specs: 工具 schema 的 ``函数名 -> (参数名 -> 类型)`` 表。空表表示请求
                没带 schema，取值按字面量猜类型（老路径）。
        """
        self.buf = seed or ""
        self.pos = 0
        self.markers = chat_protocol.markers_from(markers)
        self.specs = specs or {}
        self.max_calls = max_calls
        self.index = -1
        self.call_id = ""
        self.function = ""
        self.in_call = False
        self.name_sent = False
        self.first_param = True
        self.param = None
        self.param_type = ""
        self.mode = ""            # ""、"stream"（字符串取值）或 "hold"（其余）
        self.hold = ""            # "hold" 模式下扣住的取值文本
        self.ws = ""              # 流式取值尾部暂扣的空白
        self.value_started = False
        self.open_quote = False   # JSON 字符串的开引号还没发出去
        # ``arguments`` 那个 JSON 对象的左花括号已经发出去、右花括号还没发。
        # 正常流在函数闭合时补右括号；被截断的调用靠 ``finish`` 补，否则客户端
        # 拼出来的 ``arguments`` 不是合法 JSON。
        self.args_open = False
        self.emitted_any = False
        #: 当前 ``<tool_call>`` 块在缓冲区里的起点；块内始终没有 ``<function=名字>``
        #: 时，整块要退回成正文（见 ``_drain`` 的 ``malformed`` 分支）。
        self.call_at = -1
        #: ``seed`` 的长度。种子里的 ``<tool_call>`` 是 prompt 里的强制开头，退回
        #: 正文时不能再把它复制一遍。
        self.seed_len = len(self.buf)
        #: 当前调用块已经被判定为畸形（没有函数名），等到 ``</tool_call>`` 再整块退回。
        self.malformed = False
        #: 块内还没有名字时留一份原文，``</tool_call>`` 到了做最后一次救回。
        self.block_text = ""
        #: 块级解析开关：默认走「攒整块 + expat」那条（对齐 vLLM 的 qwen3_xml），
        #: 逐字符状态机只作为 ``False`` 时的旧路径保留。
        self.deferred = True
        self.block_from = self.pos
        if self.buf.rstrip().endswith(self.markers["tool_open"]):
            # seed 是 ``tool_choice: required`` 的强制开头，生成从块内开始。
            self.in_call = True
            self.call_at = 0
            self.block_from = len(self.buf)

    _INVOKE_NAME = re.compile(r"<\s*invoke_name\s*>\s*([A-Za-z_][\w.-]*)\s*<")
    _INVOKE_ARGS = re.compile(r"<\s*arguments\s*>(.*?)(?:</\s*arguments\s*>|$)", re.S)
    #: 裸的参数对：``<parameter=名字>值``，闭合标记可有可无（截断时没有）。
    _PARAM = re.compile(
        r"<\s*param" + r"eter\s*(?:=\s*|name\s*=\s*[\"']?)([A-Za-z_][\w.-]*)[\"']?\s*>"
        r"(.*?)(?:</\s*param" + r"eter\s*>|$)",
        re.S)

    def _emit_block(self, block: str, out: list[dict]) -> None:
        """把一整块原文变成 0 或 1 个调用，发不出调用就退回正文。"""
        mk = self.markers
        xml_calls = parse_xml_block(block, self.specs)
        calls: list[tuple[str, dict]] = []
        if xml_calls:
            calls = [(self._repair_name(n), a) for n, a in xml_calls]
        else:
            salv = self._salvage(block)
            if salv:
                calls = [(self._repair_name(salv[0]), salv[1])]
        if calls and self.specs:
            fitted = [(self._fit_by_args(self._repair_name(n), a), a) for n, a in calls]
            calls = [(n, self._keep_declared(n, a)) for n, a in fitted]
            bad = [n for n, _ in calls if n not in self.specs]
            if bad:
                calls = []
        if not calls:
            head = "" if self.call_at < self.seed_len else mk["tool_open"]
            print(f"[tool] unsalvageable block -> content: "
                  f"{block[:200]!r}", flush=True)
            out.append(self._text(head + block))
            self.in_call = False
            return
        for name, args in calls:
            self.index += 1
            self.call_id = "call_" + uuid.uuid4().hex[:24]
            d = self._delta("", name)
            if d:
                out.append(d)
            d = self._delta(json.dumps(args, ensure_ascii=False))
            if d:
                out.append(d)
        self.in_call = False

    def _repair_name(self, name: str) -> str:
        """把写坏的工具名拉回 schema 里的名字：只认唯一候选，含糊的一律不动。

        实测的坏名字是被截断的片段（``list`` ← ``list_dir``、``me`` ←
        ``read_image``）。能唯一对上声明的名字就修；对上多个或对不上，原样返回，
        由调用点决定退回正文。

        Args:
            name: 从 ``<function=名字>`` 里读到的原文。

        Returns:
            修好的名字，或原文。
        """
        if not self.specs or name in self.specs:
            return name
        key = name.strip().strip("_").lower()
        if not key:
            return name
        cand = [s for s in self.specs
                if s.lower() == key or s.lower().startswith(key)
                or s.lower().endswith(key)]
        return cand[0] if len(cand) == 1 else name

    def _fit_by_args(self, name: str, args: dict) -> str:
        """名字没声明过时，用参数名把调用拉回唯一一个声明过的工具。

        实测的形状是模型把「跑一条命令」写成 ``<functionterminal_call>``，参数却是
        ``{"command": ..., "description": ...}``——名字是编的，参数是真的。参数名集合
        恰好只落在一个工具的声明参数里时，那个工具就是它想要的；落在多个工具上或者
        一个都落不上时原样返回。

        Args:
            name: 解析出来的工具名，可能不在 schema 里。
            args: 同一块里取出的参数。

        Returns:
            拉回来的工具名，或原文。
        """
        if not self.specs or name in self.specs:
            return name
        keys = {k for k in args if isinstance(k, str)}
        if not keys:
            return name
        fit = [fn for fn, props in self.specs.items() if keys <= set(props)]
        if len(fit) != 1:
            return name
        head = name.strip("_").lower()
        if len(keys) >= 2 or (head[:3] and fit[0].lower().startswith(head[:3])):
            return fit[0]
        return name

    def _keep_declared(self, name: str, args: dict) -> dict:
        """把标签残渣从参数里剔掉，声明过的参数一律保留。

        模型会把参数标签套错：``<function=terminal_list>`` 里再写一层
        ``<parameter=terminal_list>``，重建后取出的参数名就是工具名本身，值还是下一个
        标签的原文。这种「键等于工具名、值还是半个标签」的项一定不是参数；其余未
        声明的键照旧保留，不少工具的参数表是开放的，按声明筛会误删。

        Args:
            name: 已经定型的工具名。
            args: 取出的参数。

        Returns:
            去掉残渣的新字典。
        """
        if not args:
            return args
        props = self.specs.get(name) or {}
        out: dict = {}
        for k, v in args.items():
            residue = (isinstance(v, str) and v.lstrip().startswith("<")
                       and ("parameter" in v or "</" in v))
            if residue and (k == name or k not in props):
                continue
            if k == name and k not in props:     # 参数名被写成了工具名本身
                continue
            out[k] = v
        return out

    def _args_from(self, block: str, name: str) -> dict | None:
        """从一个畸形块里取出参数：先找内嵌的 JSON，再退回 ``<parameter=...>``。

        Args:
            block: ``<tool_call>`` 块原文。
            name: 已经认下来的工具名，用来按 schema 定型裸参数。

        Returns:
            参数字典；两种都取不到时为空字典。
        """
        dec = json.JSONDecoder()
        for m in re.finditer(r"\{", block):
            try:
                obj, _ = dec.raw_decode(block[m.start():])
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            for key in ("arguments", "parameters", "input"):
                val = obj.get(key)
                if isinstance(val, str):
                    try:
                        val = json.loads(val)
                    except Exception:
                        continue
                if isinstance(val, dict):
                    return val
        args: dict[str, Any] = {}
        for pm in self._PARAM.finditer(block):
            pname, raw = pm.group(1), pm.group(2)
            args[pname] = chat_protocol.convert_param(
                raw, chat_protocol.param_type(self.specs, name, pname))
        return args

    def _salvage(self, block: str) -> tuple[str, dict] | None:
        """块内始终没有 ``<function=名字>`` 时，整块原文里再认一次名字和参数。

        实测的退化写法有四种，按可信度依次试：名字和 ``function`` 粘在一起
        （``<functionterminal_call>``）、anthropic 式 ``<invoke_name>``、正文里内嵌
        的 opencode/json 式 ``{"name": ..., "arguments": {...}}``、以及整块里唯一
        出现一个声明过的工具名。名字认不出的一律不猜：宁可退回正文，也不伪造
        客户端不认识的调用。

        Args:
            block: ``<tool_call>`` 标签之间的原文。

        Returns:
            ``(工具名, 参数)``；认不出来时为 ``None``。
        """
        def known(name: str) -> bool:
            return not self.specs or name in self.specs

        m = re.search(r"<\s*function([A-Za-z_][\w.-]*)\s*>", block)
        if m:
            # 名字可能是编出来的（``terminal_call`` 并不在 schema 里），先照原样
            # 命名，由调用点的 ``_fit_by_args`` 按参数名决定它到底是哪个工具。
            name = m.group(1)
            return name, self._args_from(block, name)
        m = self._INVOKE_NAME.search(block)
        if m and known(m.group(1)):
            name = m.group(1)
            am = self._INVOKE_ARGS.search(block[m.end():])
            if am:
                try:
                    args = json.loads(am.group(1).strip() or "{}")
                except Exception:
                    args = {}
                if isinstance(args, dict) and args:
                    return name, args
            return name, self._args_from(block, name)
        dec = json.JSONDecoder()
        for mm in re.finditer(r"\{", block):
            try:
                obj, _ = dec.raw_decode(block[mm.start():])
            except Exception:
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                continue
            name = obj["name"].strip()
            if known(name):
                return name, self._args_from(block, name)
        hits = [s for s in self.specs
                if re.search(r"(?<![\w.-])" + re.escape(s) + r"(?![\w.-])", block)]
        if len(hits) == 1:
            return hits[0], self._args_from(block, hits[0])
        return None

    def _delta(self, arguments: str, name: str | None = None) -> dict | None:
        """构造一条 ``tool_calls`` 增量；该被压掉时返回 ``None``。

        Args:
            arguments: 这条增量的 ``function.arguments`` 片段。
            name: 只在引入调用的那个片段上给函数名；后续片段一律 ``None``，
                客户端据此判断是否需要期待新的 ``id``/``type`` 对。

        Returns:
            ``{"tool_calls": [...]}`` 载荷；``parallel_tool_calls: false`` 已经
            满足后返回 ``None``——调用方据此对多余的调用什么都不发。
        """
        if self.max_calls is not None and self.index >= self.max_calls:
            return None                     # parallel_tool_calls: false，多余的直接丢
        fn: dict = {"arguments": arguments}
        if name is not None:
            fn["name"] = name
        tc: dict = {"index": self.index, "function": fn}
        if name is not None:                # 引入这个调用的片段
            tc["id"] = self.call_id
            tc["type"] = "function"
        self.emitted_any = True
        return {"tool_calls": [tc]}

    def _text(self, text: str) -> dict:
        """把一段退化的调用整块交回正文。

        与 ``_delta`` 的载荷区分开：``{"content": ...}`` 走 content 通道，不是
        ``tool_calls``。enginex 的 qwen3_coder 解析器在同样输入下给出的也是正文，
        外壳照做，客户端因此看到一段读不懂的文本、可以重试，而不是一条
        ``name=""`` 的调用。

        Args:
            text: 要退回的原文，含 ``<tool_call>`` 标记本身。

        Returns:
            ``{"content": text}``。
        """
        return {"content": text}

    def _value_fragment(self, text: str) -> list[dict]:
        """吃进原始取值文本，把此刻已经定型的参数片段发出去。

        字符串值可以边到边流；非字符串不行，因为客户端已经收到引号之后，一个
        被当成字符串读走的数字就没法再变回数字。模式由 schema 声明的类型决定，
        没有 schema 时才退回按第一个字符猜。``hold`` 把文本攒着，到闭合标记时
        强制类型后整体 dump；``stream`` 转义后直接转发。

        Args:
            text: 新到手的取值文本，不含闭合标记。

        Returns:
            零条或多条 ``tool_calls`` 增量。尾部空白暂扣不发，``"1 "`` 的值因此
            去掉补白，与非流式路径上 ``convert_param`` 的结果一致。
        """
        if not text:
            return []
        if not self.value_started:
            text = text.lstrip()            # 取值两端的空白是格式的一部分
            if not text:
                return []
            self.value_started = True
            if self.param_type:
                # 声明了类型：只有字符串族能边到边流。
                self.mode = ("stream" if chat_protocol.is_string_type(self.param_type)
                             else "hold")
            else:
                self.mode = "hold" if text[0] in _JSON_LITERAL_HEAD else "stream"
            # 流式取值的第一片要自带 JSON 的开引号；卡在「等第一个字符」上的
            # 客户端靠它知道参数值开始了。
            self.open_quote = self.mode == "stream"
        if self.mode == "hold":
            self.hold += text
            return []
        combined = self.ws + text
        body = combined.rstrip()            # 尾部空白暂时不发
        if not body:
            self.ws = combined
            return []
        self.ws = combined[len(body):]
        fragment = _json_escape(body)
        if self.open_quote:
            fragment = '"' + fragment
            self.open_quote = False
        d = self._delta(fragment)
        return [d] if d else []

    def _close_param(self) -> list[dict]:
        """发出结束当前参数取值的那个片段。

        Returns:
            零条或一条增量。``hold`` 模式先把值按 schema 类型转好再整体 dump，
            参数流因此与 ``json.dumps`` 的结果完全一致；``stream`` 模式只补上
            收尾引号。
        """
        out: list[dict] = []
        if self.mode == "hold":
            value = chat_protocol.convert_param(self.hold, self.param_type)
            d = self._delta(json.dumps(value, ensure_ascii=False))
        elif self.mode == "stream":
            d = self._delta('"')            # 收掉字符串的引号
        else:
            d = self._delta('""')           # 空值（或只有空白）
        if d:
            out.append(d)
        self.param = None
        self.param_type = ""
        self.mode = ""
        self.hold = self.ws = ""
        self.value_started = False
        self.open_quote = False
        return out

    def push(self, piece: str) -> list[dict]:
        """解析一段流式文本。

        Args:
            piece: 引擎为一个 token 给出的增量文本。

        Returns:
            这一段之后才定型的 ``tool_calls`` 增量；标记或扣住的类型还没收齐时
            为空。
        """
        self.buf += piece
        return self._drain(final=False)

    def finish(self) -> list[dict]:
        """在流末尾把被截断的调用收尾。

        Returns:
            剩下的增量，包括标记提前结束的调用的收尾片段。没有这一步，被
            ``max_tokens`` 截断的调用会让客户端收到一个没有结束的
            ``arguments`` 字符串。
        """
        return self._drain(final=True)

    def _marker_name(self, pos: int, tag: str) -> tuple[int, str] | None:
        """一个 ``<name=...>`` 开标签的名字与右尖括号下标。

        名字里不允许有换行：模板把名字写在同一行，换行说明这一截是正文而不是
        新标记。

        Args:
            pos: 开标签的起始下标。
            tag: 开标签本身。

        Returns:
            ``(名字右尖括号下标, 名字)``；名字还没写完时为 ``None``。
        """
        start = pos + len(tag)
        head_end = self.buf.find(">", start)
        newline = self.buf.find("\n", start)
        if head_end < 0 or (0 <= newline < head_end):
            return None
        return head_end, self.buf[start:head_end].strip()

    def _bare_name_tag(self) -> tuple[str, int] | None:
        """缓冲区里最靠前的一个「裸名字标签」：``<名字>``，名字必须是 schema 里的工具。

        只认一个完整的开标签（同一行、有 ``>``），所以正文里的 ``<file>`` 之类
        不会误命中；名字取自 ``self.specs``，未声明的名字一律不认。

        Returns:
            ``(工具名, 标签之后的下标)``；没有这样的标签时为 ``None``。
        """
        start = self.pos
        while True:
            i = self.buf.find("<", start)
            if i < 0:
                return None
            j = self.buf.find(">", i)
            newline = self.buf.find("\n", i)
            if j < 0:
                return None
            if 0 <= newline < j:                # 跨行：这一截不是标签
                start = i + 1
                continue
            name = self.buf[i + 1:j].strip()
            if name in self.specs:
                return name, j + 1
            start = i + 1

    def _next_marker(self) -> tuple[int, str, str] | None:
        """缓冲区里最靠前的下一个结构标记。

        Returns:
            ``(下标, 种类, 名字)``；种类是 ``fn`` / ``param`` / ``fn_close`` /
            ``call_close``，闭合标记的名字为空。没有任何标记时为 ``None``。开
            标记的名字还没写完时也返回 ``None``：那一截要等下一个 token。
        """
        best: tuple[int, str, str] | None = None
        for kind, key in (("fn", "function_open"), ("param", "param_open"),
                          ("fn_close", "function_close"),
                          ("call_close", "tool_close")):
            tag = self.markers[key]
            i = self.buf.find(tag, self.pos)
            if i < 0:
                continue
            name = ""
            if kind in ("fn", "param"):
                parsed = self._marker_name(i, tag)
                if parsed is None:
                    continue                # 名字没写完，等它到齐
                name = parsed[1]
            if best is None or i < best[0]:
                best = (i, kind, name)
        return best

    def _drain_deferred(self, final: bool) -> list[dict]:
        """攒整块、块尾一次性解析（对齐 vLLM 的 ``qwen3_xml`` 延迟解析）。

        块内不再按字符推状态机：``<tool_call>`` 到 ``</tool_call>`` 之间的原文
        整体交给 :func:`utils.tool_xml.parse_block`。参数里的裸 ``<``、写错位置
        的闭合、缺等号的开标签都由那次重建吸收掉，只有整块认不出调用时才退回
        正文——这比逐字符扫描更不容易被脏字符带偏。

        Args:
            final: 流末尾时为 ``True``；此时把没闭合的块按截断处理。

        Returns:
            本趟产出的增量。
        """
        mk = self.markers
        open_tag, close_tag = mk["tool_open"], mk["tool_close"]
        out: list[dict] = []
        while True:
            if not self.in_call:
                i = self.buf.find(open_tag, self.pos)
                if i < 0:
                    # 尾部可能正是一个没写完的开标记，先扣着。
                    keep = len(open_tag) - 1
                    safe = max(self.pos, len(self.buf) - keep)
                    if safe > self.pos:
                        out.append(self._text(self.buf[self.pos:safe]))
                        self.pos = safe
                    break
                if i > self.pos:
                    out.append(self._text(self.buf[self.pos:i]))
                self.call_at = i
                self.pos = i + len(open_tag)
                self.block_from = self.pos
                self.in_call = True
                continue
            j = self.buf.find(close_tag, self.block_from)
            if j < 0:
                if final:
                    block = self.buf[self.block_from:]
                    self.pos = len(self.buf)
                    self._emit_block(block, out)
                break
            block = self.buf[self.block_from:j]
            self.pos = j + len(close_tag)
            self._emit_block(block, out)
            if self.max_calls is not None and self.index + 1 >= self.max_calls:
                break
        return out

    def _drain(self, final: bool) -> list[dict]:
        """按缓冲区当前的进展推进状态机。

        Args:
            final: 流末尾时为 ``True``，此时直接收掉被截断的参数，不再等它的
                闭合标记。

        Returns:
            本趟产出的增量，按发出顺序排列。
        """
        if self.deferred:
            return self._drain_deferred(final)
        mk = self.markers
        out: list[dict] = []
        while True:
            if not self.in_call:
                i = self.buf.find(mk["tool_open"], self.pos)
                if i < 0:
                    # 开头标记没收完整之前什么都不做：缓冲区只追加，而这些
                    # 标记只按完整形式匹配，所以 ``pos`` 必须原地不动，否则
                    # 后面的片段会被跳过。
                    break
                self.pos = i + len(mk["tool_open"])
                self.in_call = True
                self.call_at = i
                self.malformed = False
                self.index += 1
                self.call_id = "call_" + uuid.uuid4().hex[:24]
                self.function = ""
                self.name_sent = False
                self.first_param = True
                self.mode = ""
                self.hold = self.ws = ""
                self.value_started = False
                self.open_quote = False
                self.args_open = False
                continue

            if self.param is not None:
                end = self.buf.find(mk["param_close"], self.pos)
                if end < 0:
                    if final:                       # 调用被截断：就地收尾
                        out += self._value_fragment(self.buf[self.pos:])
                        self.pos = len(self.buf)
                        out += self._close_param()
                        break
                    safe = len(self.buf) - (len(mk["param_close"]) - 1)
                    if safe > self.pos:
                        out += self._value_fragment(self.buf[self.pos:safe])
                        self.pos = safe
                    break
                out += self._value_fragment(self.buf[self.pos:end])
                self.pos = end + len(mk["param_close"])
                out += self._close_param()
                continue

            if not self.name_sent and self.specs:
                # 退化写法：模型把函数名写成了自己的标签，没有 ``<function=``。
                # agent 历史长到十几轮之后偶发，实测形状是
                # ``<tool_call>\n<list_dir>\n<parameter=path>\ndocs``。名字在
                # schema 里认得出，就把这个标签当 ``<function=名字>`` 收下——
                # 丢掉它等于让 harness 报 unknown tool ""、整轮会话失败。
                bare = self._bare_name_tag()
                if bare is not None:
                    name, after = bare
                    self.function = name
                    d = self._delta("", name)
                    self.name_sent = True
                    if d:
                        out.append(d)
                    self.pos = after
                    continue
            nxt = self._next_marker()
            if nxt is None:
                break                           # 等标记收完整（见上）
            pos, kind, name = nxt
            if (kind == "fn" and not name) or (kind != "fn" and not self.name_sent):
                # 调用块里始终没有函数名：模型把 ``<function=名字>`` 丢了（W8A8
                # 下偶发），或者它直接写了参数正文。这里绝不产出 ``name=""`` 的
                # 调用——enginex 的 qwen3_coder 在同样输入下交出的是正文，外壳
                # 照做。空名字的调用会被客户端当成 unknown tool，而按
                # toolCallId 对齐工具来源的 harness 会直接判整轮会话失败。
                self.malformed = True
                if kind == "call_close":
                    stop = pos + len(mk["tool_close"])
                    body_from = self.call_at + len(mk["tool_open"])
                    salv = self._salvage(self.buf[body_from:stop])
                    if salv is not None:
                        salv_name, salv_args = salv
                        d = self._delta(json.dumps(salv_args, ensure_ascii=False),
                                        salv_name)
                        if d:
                            out.append(d)
                        print(f"[tool] salvaged block as {salv_name}: "
                              f"{self.buf[self.call_at:stop][:200]!r}", flush=True)
                        self.function = salv_name
                        self.name_sent = True
                        self.malformed = False
                        self.args_open = False
                        self.pos = stop
                        self.in_call = False
                        self.param = None
                        continue
                    # 留一条现场记录：模型究竟是漏了 ``<function=``，还是把标记
                    # 的后半个写坏了（``</parameter`` 少了 ``>``）。排查量化对
                    # 结构 token 的影响时，这一行比任何猜测都直接。
                    print(f"[tool] nameless block -> content: "
                          f"{self.buf[self.call_at:stop][:200]!r}", flush=True)
                    # 种子里的 ``<tool_call>`` 是 prompt 的强制开头，退回正文时
                    # 不能再复制一遍。
                    head = "" if self.call_at < self.seed_len else mk["tool_open"]
                    out.append(self._text(head + self.buf[body_from:stop]))
                    self.pos = stop
                    self.in_call = False
                    self.param = None
                    self.malformed = False
                    continue
                if kind in ("fn", "param"):
                    tag = mk["function_open"] if kind == "fn" else mk["param_open"]
                    self.pos = self._marker_name(pos, tag)[0] + 1
                else:
                    self.pos = pos + len(mk["function_close"])
                continue
            if kind == "fn":
                self.function = self._repair_name(name)
                if self.specs and self.function not in self.specs:
                    # 名字认得不像任何一个声明的工具：宁可退回正文，也不发一条
                    # 客户端必然判 unknown tool 的调用。
                    print(f"[tool] unknown name {self.function!r} in "
                          f"{self.buf[self.call_at:pos + 40][:200]!r}", flush=True)
                    self.malformed = True
                    self.pos = self._marker_name(pos, mk["function_open"])[0] + 1
                    continue
                d = self._delta("", self.function) if not self.name_sent else None
                self.name_sent = True
                if d:
                    out.append(d)
                self.pos = self._marker_name(pos, mk["function_open"])[0] + 1
                continue
            if kind == "param":
                prefix = ("{" if self.first_param else ", ")
                d = self._delta(prefix + json.dumps(name, ensure_ascii=False) + ": ")
                if d:
                    out.append(d)
                self.first_param = False
                self.args_open = True
                self.param = name
                self.param_type = chat_protocol.param_type(self.specs, self.function, name)
                self.pos = self._marker_name(pos, mk["param_open"])[0] + 1
                continue
            if kind == "call_close":
                # 正常流已经在函数闭合时补过右括号；缺函数闭合标记的畸形流
                # 在这里补，免得客户端拿到不完整的 JSON。
                d = self._delta("}" if self.args_open else "")
                if d:
                    out.append(d)
                self.args_open = False
                self.pos = pos + len(mk["tool_close"])
                self.in_call = False
                self.param = None
                continue
            # 函数闭合：补上 JSON 的右花括号
            d = self._delta("}" if self.args_open else "{}")
            if d:
                out.append(d)
            self.args_open = False
            self.pos = pos + len(mk["function_close"])
        # 被 token 预算截断的调用：右括号不能缺，否则累积出来的 arguments 解析
        # 不动，而调用本身已经完整（参数值可能只缺尾部）。
        if final and self.in_call and (self.malformed or not self.name_sent):
            # 截断时连函数名都没写出来：这块就不是调用，把剩下的原文交给正文，
            # 别拼一条半截的调用出去。
            body_from = self.call_at + len(mk["tool_open"])
            head = "" if self.call_at < self.seed_len else mk["tool_open"]
            out.append(self._text(head + self.buf[body_from:]))
            self.in_call = False
            self.param = None
            self.malformed = False
        elif final and self.in_call and self.args_open:
            d = self._delta("}")
            if d:
                out.append(d)
            self.args_open = False
        return out
