"""bar 数据路径: 只接受全字段 schema; 1 分钟 bar 按截面落点聚合。

真实依赖 (numpy/pandas) 缺失时跳过数值用例, 其余解析用例在没有依赖的解释器里
也会跑。
运行: python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入被测模块)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jinyicup import bars as sm  # noqa: E402
from jinyicup import features  # noqa: E402
from jinyicup.config import TRAIN_CONFIG  # noqa: E402
from jinyicup.features import _bar_source  # noqa: E402

HAS_PANDAS = hasattr(pd, "Timestamp")
HAS_NUMPY = not getattr(np, "__is_stub__", False)


class _Query:
    def __init__(self, frame):
        self._frame = frame

    def df(self):
        return self._frame


def _bar_rows(stamps, instrument="000001", pre_close=10.0, adjust=1.0):
    rows = []
    for i, stamp in enumerate(stamps):
        close = 10.0 + i / 100.0
        row = {"date": stamp, "instrument": instrument, "pre_close": pre_close,
               "open": close, "high": close + 0.01, "low": close - 0.01, "close": close,
               "deal_number": 1.0, "volume": 1.0, "amount": 1.0}
        if adjust is not None:
            row["adjust_factor"] = adjust
        for level in range(1, 6):
            row[f"ask_price{level}"] = close + 0.01
            row[f"bid_price{level}"] = close - 0.01
            row[f"ask_volume{level}"] = 10.0
            row[f"bid_volume{level}"] = 10.0
            row[f"ask_num_orders{level}"] = 2.0
            row[f"bid_num_orders{level}"] = 2.0
        rows.append(row)
    return rows


@unittest.skipUnless(HAS_PANDAS and HAS_NUMPY, "需要真实的 numpy/pandas")
class LoadBarsSchemaTest(unittest.TestCase):
    def _load(self, frame, table="val_stock_bar30m"):
        with mock.patch.object(sm.dai, "query", lambda sql, **k: _Query(frame)):
            return sm.load_bars({"bar30m": table}, "2022-01-04 00:00:00",
                                "2022-01-04 23:59:59", ["000001"])

    def test_missing_instrument_column_raises_with_table_name(self):
        import pandas as pd

        rows = _bar_rows(["2022-01-04 09:30:00"])
        for row in rows:
            row.pop("instrument")
        frame = pd.DataFrame(rows)
        with self.assertRaises(ValueError) as ctx:
            self._load(frame)
        self.assertIn("val_stock_bar30m", str(ctx.exception))

    def test_missing_snapshot_column_raises_with_table_name(self):
        import pandas as pd

        rows = _bar_rows(["2022-01-04 09:30:00"])
        for row in rows:
            row.pop("close")
        frame = pd.DataFrame(rows)
        with self.assertRaises(ValueError) as ctx:
            self._load(frame)
        self.assertIn("val_stock_bar30m", str(ctx.exception))

    def test_unavailable_30m_falls_back_to_1m(self):
        import pandas as pd

        frame = pd.DataFrame(_bar_rows(["2022-01-04 09:30:00"]))

        def query(sql, **kwargs):
            if "val_stock_bar30m" in sql:
                raise RuntimeError("permission denied")
            return _Query(frame)

        with mock.patch.object(sm.dai, "query", query):
            bars, source = sm.load_bars(
                {"bar30m": "val_stock_bar30m", "bar1m": "val_stock_bar1m"},
                "2022-01-04 00:00:00", "2022-01-04 23:59:59", ["000001"])
        self.assertEqual(source, "1m")
        self.assertEqual(len(bars), 1)


@unittest.skipUnless(HAS_PANDAS and HAS_NUMPY, "需要真实的 numpy/pandas")
class Aggregate1mTest(unittest.TestCase):
    def test_minutes_map_to_section_ends(self):
        import pandas as pd

        stamps = ["2022-01-04 09:16:00", "2022-01-04 09:25:00", "2022-01-04 09:30:00",
                  "2022-01-04 10:00:00", "2022-01-04 12:00:00",
                  "2022-01-04 14:25:00", "2022-01-04 14:30:00",
                  "2022-01-04 14:31:00", "2022-01-04 15:00:00"]
        frame = pd.DataFrame(_bar_rows(stamps))
        calls = []

        def query(sql, **kwargs):
            calls.append((sql, kwargs.get("filters")))
            return _Query(frame)

        with mock.patch.object(sm.dai, "query", query):
            bars, source = sm.load_bars({"bar1m": "val_stock_bar1m"},
                                        "2022-01-04 00:00:00",
                                        "2022-01-04 23:59:59", ["000001"])

        self.assertEqual(source, "1m")
        self.assertEqual(list(bars.columns), ["date", "instrument"] + sm.SNAPSHOT_COLS)
        got = [ts.strftime("%H:%M") for ts in pd.to_datetime(bars["date"])]
        self.assertEqual(got, ["09:30", "10:00", "13:30", "14:30"])

        first = bars.iloc[0]
        self.assertAlmostEqual(first["open"], 10.00, places=6)
        self.assertAlmostEqual(first["close"], 10.02, places=6)
        self.assertAlmostEqual(first["high"], 10.03, places=6)
        self.assertAlmostEqual(first["low"], 9.99, places=6)
        self.assertAlmostEqual(first["volume"], 3.0, places=6)
        self.assertAlmostEqual(first["deal_number"], 3.0, places=6)

        # 每个分块查询带 10 天回看
        self.assertTrue(calls)
        self.assertTrue(calls[0][1]["date"][0].startswith("2021-12-25"))

    def test_bars_after_last_section_are_dropped(self):
        import pandas as pd

        stamps = ["2022-01-04 14:31:00", "2022-01-04 15:00:00"]
        frame = pd.DataFrame(_bar_rows(stamps))
        with mock.patch.object(sm.dai, "query", lambda sql, **k: _Query(frame)):
            bars, _ = sm.load_bars({"bar1m": "val_stock_bar1m"}, "2022-01-04 00:00:00",
                                   "2022-01-04 23:59:59", ["000001"])
        self.assertEqual(len(bars), 0)
        self.assertEqual(list(bars.columns), ["date", "instrument"] + sm.SNAPSHOT_COLS)


@unittest.skipUnless(HAS_PANDAS and HAS_NUMPY, "需要真实的 numpy/pandas")
class AdjustFactorTest(unittest.TestCase):
    def test_one_minute_table_without_adjust_factor_raises_with_table_name(self):
        import pandas as pd

        frame = pd.DataFrame(_bar_rows(["2022-01-04 09:30:00"], adjust=None))
        with mock.patch.object(sm.dai, "query", lambda sql, **k: _Query(frame)):
            with self.assertRaises(ValueError) as ctx:
                sm.load_bars({"bar1m": "val_stock_bar1m"}, "2022-01-04 00:00:00",
                             "2022-01-04 23:59:59", ["000001"])
        self.assertIn("val_stock_bar1m", str(ctx.exception))
        self.assertIn("adjust_factor", str(ctx.exception))

    def test_adjust_factor_derives_pre_close_and_is_not_returned(self):
        import pandas as pd

        rows = (_bar_rows(["2022-01-03 14:30:00"], pre_close=9.5, adjust=1.0)
                + _bar_rows(["2022-01-04 09:30:00"], pre_close=float("nan"), adjust=1.1))
        frame = pd.DataFrame(rows)
        with mock.patch.object(sm.dai, "query", lambda sql, **k: _Query(frame)):
            bars, source = sm.load_bars({"bar1m": "val_stock_bar1m"},
                                        "2022-01-04 00:00:00",
                                        "2022-01-04 23:59:59", ["000001"])
        self.assertEqual(source, "1m")
        self.assertEqual(list(bars.columns), ["date", "instrument"] + sm.SNAPSHOT_COLS)
        self.assertAlmostEqual(float(bars.iloc[0]["pre_close"]), 11.0, places=6)


class BarSourceTest(unittest.TestCase):
    @unittest.skipUnless(HAS_PANDAS and HAS_NUMPY, "需要真实的 numpy/pandas")
    def test_unavailable_30m_falls_back_to_1m(self):
        import pandas as pd

        ends = pd.DataFrame({"date": ["2022-01-04 09:30:00", "2022-01-04 10:00:00"]})

        def query(sql, **kwargs):
            if "val_stock_bar30m" in sql:
                raise RuntimeError("permission denied")
            return _Query(ends)

        logs = []
        with mock.patch.object(sm.dai, "query", query):
            source, stamps = _bar_source({"bar30m": "val_stock_bar30m",
                                             "bar1m": "val_stock_bar1m"},
                                            "2022-01-03 00:00:00",
                                            "2022-01-05 23:59:59",
                                            TRAIN_CONFIG, logs.append)
        self.assertEqual(source, "1m")
        self.assertEqual([str(pd.Timestamp(s)) for s in stamps],
                         ["2022-01-04 09:30:00", "2022-01-04 10:00:00"])
        self.assertTrue(any("val_stock_bar30m" in line for line in logs))

    @unittest.skipUnless(HAS_PANDAS and HAS_NUMPY, "需要真实的 numpy/pandas")
    def test_empty_30m_falls_back_to_1m(self):
        import pandas as pd

        empty = pd.DataFrame({"date": []})
        ends = pd.DataFrame({"date": ["2022-01-04 09:30:00", "2022-01-04 10:00:00"]})

        def query(sql, **kwargs):
            return _Query(empty if "bar30m" in sql else ends)

        logs = []
        with mock.patch.object(sm.dai, "query", query):
            source, stamps = _bar_source({"bar30m": "val_stock_bar30m",
                                             "bar1m": "val_stock_bar1m"},
                                            "2022-01-03 00:00:00",
                                            "2022-01-05 23:59:59",
                                            TRAIN_CONFIG, logs.append)
        self.assertEqual(source, "1m")
        self.assertEqual([str(pd.Timestamp(s)) for s in stamps],
                         ["2022-01-04 09:30:00", "2022-01-04 10:00:00"])
        self.assertTrue(any("val_stock_bar30m" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
