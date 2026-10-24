"""数据源解析: 注入的 datasources 是唯一的行情来源 (ADR-0002)。

找不到行情表时报错, 不回退到正式环境表名, 也不读任何 JYC_* 环境变量。
本地/容器缺 numpy、pandas、dai 时用 tests/stubs.py 的桩模块导入 submission_main,
只测解析逻辑。

运行: python -m unittest discover -s tests -v
"""

import inspect
import os
import sys
import types
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入被测模块)

from jinyicup import datasources as sm  # noqa: E402
from jinyicup.config import TRAIN_CONFIG  # noqa: E402


class ResolveTableTest(unittest.TestCase):
    def test_semantic_key_exact_match(self):
        self.assertEqual(sm.resolve_table({"bar1m": "val_stock_bar1m"}, "bar1m"),
                         "val_stock_bar1m")

    def test_table_name_as_key_uses_alias(self):
        ds = {"stock_bar1m": "cpt_jyc_2026_val_stock_bar1m"}
        self.assertEqual(sm.resolve_table(ds, "bar1m"), "cpt_jyc_2026_val_stock_bar1m")

    def test_list_of_table_names(self):
        ds = ["cpt_jyc_2026_val_stock_bar1m", "cpt_jyc_2026_val_instruments"]
        self.assertEqual(sm.resolve_table(ds, "bar1m"), "cpt_jyc_2026_val_stock_bar1m")
        self.assertEqual(sm.resolve_table(ds, "instruments"),
                         "cpt_jyc_2026_val_instruments")

    def test_object_with_name(self):
        table = types.SimpleNamespace(name="val_stock_bar1m")
        self.assertEqual(sm.resolve_table({"bar1m": table}, "bar1m"), "val_stock_bar1m")

    def test_object_with_str_only(self):
        class Handle:
            def __init__(self, name):
                self._name = name

            def __str__(self):
                return self._name

        ds = {
            "bar1m": Handle("val_stock_bar1m"),
            "bar5m": Handle("val_stock_bar5m"),
            "bar15m": Handle("val_stock_bar15m"),
            "bar30m": Handle("val_stock_bar30m"),
        }
        self.assertEqual(sm.resolve_table(ds, "bar1m"), "val_stock_bar1m")
        self.assertEqual(sm.resolve_table(ds, "bar30m"), "val_stock_bar30m")

    def test_nested_table_name_key(self):
        self.assertEqual(
            sm.resolve_table({"vwap": {"table_name": "val_vwap"}}, "vwap"),
            "val_vwap",
        )

    def test_nested_dict_value(self):
        for shape in ({"name": "val_vwap"}, {"table": "val_vwap"}, {"id": "val_vwap"}):
            with self.subTest(shape=shape):
                self.assertEqual(sm.resolve_table({"vwap": shape}, "vwap"), "val_vwap")

    def test_exact_key_beats_alias(self):
        ds = {"stock_bar1m": "alias_bar1m", "bar1m": "exact_bar1m"}
        self.assertEqual(sm.resolve_table(ds, "bar1m"), "exact_bar1m")

    def test_bar15m_never_matches_bar5m(self):
        self.assertIsNone(sm.resolve_table({"bar15m": "val_bar15m"}, "bar5m"))

    def test_bar5m_matches_bar5m_alias(self):
        self.assertEqual(sm.resolve_table({"bar5m": "val_bar5m"}, "bar5m"), "val_bar5m")

    def test_missing_market_raises_with_injected_keys(self):
        with self.assertRaises(KeyError) as ctx:
            sm.resolve_table({"bar30m": "val_bar30m"}, "bar1m", required=True)
        self.assertIn("val_bar30m", str(ctx.exception))

    def test_optional_missing_returns_none(self):
        self.assertIsNone(sm.resolve_table({"bar1m": "val_bar1m"}, "bar30m"))

    def test_does_not_read_jyc_env_tables(self):
        with mock.patch.dict(os.environ, {"JYC_BAR1M_TABLE": "env_bar1m"}):
            self.assertIsNone(sm.resolve_table({}, "bar1m"))
        self.assertNotIn("JYC_", inspect.getsource(sm))


class _Frame:
    """section_frame 用到的最小 DataFrame 形状; 无 pandas 的解释器也能跑。"""

    def __init__(self, rows):
        self._rows = [dict(r) for r in rows]

    def __setitem__(self, key, value):
        values = list(value) if isinstance(value, (list, tuple)) else [value] * len(self._rows)
        for row, v in zip(self._rows, values):
            row[key] = v

    def __getitem__(self, key):
        return [row[key] for row in self._rows]

    def astype(self, _dtype):
        return self

    def drop_duplicates(self, _cols):
        return self

    def sort_values(self, _cols):
        return self

    def reset_index(self, drop=False):
        return self


class _Query:
    def __init__(self, frame):
        self._frame = frame

    def df(self):
        return self._frame


class SectionFrameTest(unittest.TestCase):
    def _run(self, datasources, instruments=None, cfg=None):
        captured = {}

        def query(sql, **kwargs):
            captured["sql"] = sql
            captured["filters"] = kwargs.get("filters")
            return _Query(_Frame([{"date": "2022-01-04 09:30:00", "instrument": "000001"}]))

        with mock.patch.object(sm.dai, "query", query), \
                mock.patch.object(sm.pd, "to_datetime", lambda v: v, create=True):
            sm.section_frame(datasources, "2022-01-03 00:00:00", "2022-01-05 23:59:59",
                             instruments, TRAIN_CONFIG if cfg is None else cfg)
        return captured

    def test_pool_falls_back_to_metadata_table(self):
        captured = self._run({})
        self.assertIn("cpt_jyc_2026_instruments", captured["sql"])
        self.assertEqual(captured["filters"]["date"],
                         ["2022-01-03 00:00:00", "2022-01-05 23:59:59"])

    def test_injected_pool_table_wins(self):
        captured = self._run({"instruments": "val_instruments"})
        self.assertIn("val_instruments", captured["sql"])
        self.assertNotIn("cpt_jyc_2026_instruments", captured["sql"])

    def test_instrument_filter_is_forwarded(self):
        captured = self._run({"instruments": "val_instruments"}, ["000001"])
        self.assertEqual(captured["filters"]["instrument"], ["000001"])

    def test_pool_key_comes_from_config(self):
        cfg = dict(TRAIN_CONFIG)
        cfg["datasources"] = dict(cfg["datasources"], instruments="pool")
        captured = self._run({"pool": "val_pool"}, cfg=cfg)
        self.assertIn("val_pool", captured["sql"])
        self.assertNotIn("cpt_jyc_2026_instruments", captured["sql"])


if __name__ == "__main__":
    unittest.main()
