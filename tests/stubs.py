"""测试用的共享依赖桩。

本地/容器里可能没有 numpy/pandas/torch/dai。测试先 import 本模块, 缺失的
依赖会装成最小的桩模块; 桩 numpy 带 `__is_stub__ = True`, 需要真实数值行为的
用例据此跳过。真实依赖存在时不改任何属性。
"""

import sys
import types

try:
    import numpy as np

    NUMPY_IS_STUB = False
except ImportError:  # pragma: no cover - 只在无 numpy 的环境里走
    np = types.ModuleType("numpy")
    np.ndarray = object
    np.float32 = float
    np.float64 = float
    np.nan = float("nan")
    np.asarray = lambda *a, **k: None
    np.isfinite = lambda *a, **k: None
    np.full = lambda *a, **k: None
    np.stack = lambda *a, **k: None
    np.__is_stub__ = True
    sys.modules["numpy"] = np
    NUMPY_IS_STUB = True


def _ensure(name, **attrs):
    """返回真实模块; 缺失时注册一个只带 attrs 的桩模块。"""
    mod = sys.modules.get(name)
    if mod is None:
        try:
            mod = __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            sys.modules[name] = mod
    for key, val in attrs.items():
        if not hasattr(mod, key):
            setattr(mod, key, val)
    return mod


pd = _ensure("pandas", DataFrame=object, Series=object)
torch = _ensure(
    "torch",
    zeros=lambda *a, **k: None,
    tensor=lambda *a, **k: None,
    from_numpy=lambda *a, **k: None,
    device=lambda *a, **k: "cpu",
    dtype=object,
)

try:
    import torch.nn as nn
except ImportError:  # pragma: no cover - 只在无 torch 的环境里走
    nn = types.SimpleNamespace(
        Module=object,
        Parameter=lambda x=None, **k: x,
        Linear=lambda *a, **k: None,
        LayerNorm=lambda *a, **k: None,
        Sequential=lambda *a, **k: None,
        TransformerEncoderLayer=lambda *a, **k: None,
        TransformerEncoder=lambda *a, **k: None,
    )
    torch.nn = nn

dai = _ensure("dai", query=lambda *a, **k: None)
