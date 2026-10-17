"""数据源解析的回归测试: 验证集环境的 datasources 不能被正式环境表名兜底。

本地/容器缺 numpy、torch、dai 时用最小桩模块导入 e2e_pipeline, 只测解析逻辑。
运行: python -m unittest discover -s tests -v
"""

import sys
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _ensure(name, **attrs):
    try:
        mod = __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        for key, val in attrs.items():
            setattr(mod, key, val)
        sys.modules[name] = mod
    for key, val in attrs.items():
        if not hasattr(mod, key):
            setattr(mod, key, val)
    return mod


np = _ensure("numpy", ndarray=object)
pd = _ensure("pandas", DataFrame=object)
torch = _ensure(
    "torch",
    zeros=lambda *a, **k: None,
    tensor=lambda *a, **k: None,
    device=lambda *a, **k: "cpu",
    dtype=object,
)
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
_ensure("dai", query=lambda *a, **k: None)

import e2e_pipeline as ep  # noqa: E402


class ResolveTableTest(unittest.TestCase):
    def test_semantic_key(self):
        ds = {"bar1m": "val_bar1m"}
        self.assertEqual(ep._table(ds, "bar1m"), "val_bar1m")

    def test_table_name_as_key(self):
        ds = {"stock_bar1m": "cpt_jyc_2026_val_stock_bar1m"}
        self.assertEqual(ep._table(ds, "bar1m"), "cpt_jyc_2026_val_stock_bar1m")

    def test_list_of_table_names(self):
        ds = ["cpt_jyc_2026_val_stock_bar1m", "cpt_jyc_2026_val_instruments"]
        self.assertEqual(ep._table(ds, "bar1m"), "cpt_jyc_2026_val_stock_bar1m")
        self.assertEqual(ep._table(ds, "instruments"), "cpt_jyc_2026_val_instruments")

    def test_object_with_name(self):
        table = types.SimpleNamespace(name="val_stock_bar1m")
        self.assertEqual(ep._table({"bar1m": table}, "bar1m"), "val_stock_bar1m")

    def test_missing_bar1m_raises_instead_of_falling_back(self):
        with self.assertRaises(KeyError):
            ep._table({"bar30m": "val_bar30m"}, "bar1m", required=True)

    def test_missing_optional_table_returns_none(self):
        self.assertIsNone(ep._table({"bar1m": "val_bar1m"}, "bar30m"))

    def test_instruments_uses_injected_table(self):
        ds = {"instruments": "val_instruments"}
        self.assertEqual(
            ep._table(ds, "instruments", default="production_instruments"),
            "val_instruments",
        )


class LoadBarsTest(unittest.TestCase):
    def test_only_bar1m_never_queries_bar30m(self):
        calls = []

        def boom(sql, **kwargs):
            calls.append(sql)
            raise RuntimeError("permission denied")

        orig_query = ep.dai.query
        orig_agg = ep._agg_from_1m
        ep.dai.query = boom
        ep._agg_from_1m = lambda ds, sd, ed, insts: "aggregated-from-1m"
        try:
            bars, src = ep.load_bars({"bar1m": "val_stock_bar1m"}, "2022-01-01", "2022-01-02", [])
        finally:
            ep.dai.query = orig_query
            ep._agg_from_1m = orig_agg
        self.assertEqual(src, "1m")
        self.assertEqual(bars, "aggregated-from-1m")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
