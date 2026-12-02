"""``xt``：coffin 自己的宿主张量层

Module: ``coffin/cxrt/xt``。

没有 numpy 的张量长什么样：

* :mod:`~cxrt.xt.dtype` —— 类型与位级转换（bf16 真的按 16 位存）；
* :mod:`~cxrt.xt.storage` —— 一块有地址的内存，宿主的与借来的；
* :mod:`~cxrt.xt.array` —— 视图：指针 + 形状 + 步长，切片/转置/广播都零拷贝；
* :mod:`~cxrt.xt.kernel` —— 内核：一份 C 源码 + 一条逐位相同的纯 Python 回退；
* :mod:`~cxrt.xt.ops` —— 语义：广播、归约、matmul、softmax、einsum。

公共面只导出 :class:`~cxrt.xt.array.Array` 与 dtype 常量，算子通过 ``ops`` 访问——
和 ``cxrt`` 里「``Array`` + ``Ops``」的分法保持同一个形状。
"""

from __future__ import annotations

from . import dtype, kernel, ops, storage
from .array import Array, as_array
from .dtype import (BF16, BOOL, BY_CODE, BY_NAME, F16, F32, F64, HType, I8, I16, I32,
                    I64, U8, U16, U32, finfo, iinfo, is_float_type, promote)
from .storage import Storage

__all__ = ["Array", "BF16", "BOOL", "BY_CODE", "BY_NAME", "F16", "F32", "F64",
           "HType", "I8", "I16", "I32", "I64", "Storage", "U8", "U16", "U32", "as_array",
           "dtype", "finfo", "iinfo", "is_float_type", "kernel", "ops", "promote",
           "storage"]
