"""截面指标的契约测试: rank IC / IC_IR / turnover / 截面 rank 与 z-score。

期望值都是独立写死的手算结果, 不复用被测实现。没有真实 numpy/pandas 的环境
(np.__is_stub__) 跳过全部用例, 指标依赖 pandas 的 rank 语义。
运行: python -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入 numpy)

import numpy as np  # noqa: E402

from jinyicup import inference, training  # noqa: E402
from jinyicup.metrics import (  # noqa: E402
    cross_section_ranks,
    cross_section_zscores,
    section_rank_ic,
    smooth_scores,
    turnover,
)

NUMPY_IS_STUB = bool(getattr(np, "__is_stub__", False))
requires_numpy = unittest.skipIf(NUMPY_IS_STUB, "需要真实的 numpy/pandas")


def _rows(*rows):
    return np.array(rows, dtype=np.float64)


@requires_numpy
class CrossSectionRanksTest(unittest.TestCase):
    def test_percentile_rank_centered_on_zero(self):
        got = cross_section_ranks(_rows([1.0, 2.0, 3.0]), min_names=3)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, (1, 3))
        for got_v, want in zip(got[0], (-1.0 / 6.0, 1.0 / 6.0, 1.0 / 2.0)):
            self.assertAlmostEqual(float(got_v), want, places=6)

    def test_rank_is_monotone_but_not_order_preserving_in_values(self):
        got = cross_section_ranks(_rows([3.0, 1.0, 2.0]), min_names=3)
        self.assertAlmostEqual(float(got[0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(got[0, 1]), -1.0 / 6.0, places=6)
        self.assertAlmostEqual(float(got[0, 2]), 1.0 / 6.0, places=6)

    def test_nan_entries_stay_nan(self):
        got = cross_section_ranks(_rows([1.0, float("nan"), 3.0]), min_names=2)
        self.assertTrue(math.isnan(float(got[0, 1])))
        self.assertAlmostEqual(float(got[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(got[0, 2]), 0.5, places=6)

    def test_rows_below_min_names_are_all_nan(self):
        target = _rows([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0])
        got = cross_section_ranks(target, min_names=3)
        self.assertTrue(np.all(np.isnan(got[0])))
        self.assertFalse(np.any(np.isnan(got[1])))

    def test_requires_two_dimensions(self):
        with self.assertRaises(ValueError):
            cross_section_ranks(np.array([1.0, 2.0, 3.0]))


@requires_numpy
class CrossSectionZScoresTest(unittest.TestCase):
    def test_population_std_zscore(self):
        got = cross_section_zscores(_rows([1.0, 2.0, 3.0]), min_names=3)
        self.assertEqual(got.dtype, np.float32)
        sd = math.sqrt(2.0 / 3.0)
        for got_v, want in zip(got[0], (-1.0 / sd, 0.0, 1.0 / sd)):
            self.assertAlmostEqual(float(got_v), want, places=5)

    def test_same_mask_as_ranks(self):
        target = _rows([1.0, float("nan"), 3.0], [1.0, 2.0, float("nan")])
        got = cross_section_zscores(target, min_names=3)
        self.assertTrue(np.all(np.isnan(got[0])))
        self.assertTrue(np.all(np.isnan(got[1])))

    def test_nan_entries_stay_nan(self):
        got = cross_section_zscores(_rows([1.0, float("nan"), 3.0]), min_names=2)
        self.assertTrue(math.isnan(float(got[0, 1])))
        self.assertAlmostEqual(float(got[0, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(got[0, 2]), 1.0, places=5)


@requires_numpy
class SectionRankIcTest(unittest.TestCase):
    def test_perfect_and_reversed_sections(self):
        pred = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        target = _rows([10.0, 20.0, 30.0, 40.0], [4.0, 3.0, 2.0, 1.0])
        ic, ir = section_rank_ic(pred, target, ["sec0", "sec1"], min_names=4)
        self.assertAlmostEqual(ic, 0.0, places=12)
        self.assertAlmostEqual(ir, 0.0, places=12)

    def test_ic_mean_and_ir(self):
        pred = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
        target = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        ic, ir = section_rank_ic(pred, target, ["a", "b", "c"], min_names=4)
        self.assertAlmostEqual(ic, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(ir, 1.0 / (3.0 * math.sqrt(8.0 / 9.0)), places=12)

    def test_min_names_skips_short_sections(self):
        pred = _rows([1.0, 2.0, 3.0, float("nan")], [1.0, 2.0, 3.0, 4.0])
        target = _rows([1.0, 2.0, 3.0, float("nan")], [1.0, 2.0, 3.0, 4.0])
        ic, ir = section_rank_ic(pred, target, ["short", "full"], min_names=4)
        self.assertAlmostEqual(ic, 1.0, places=12)
        self.assertAlmostEqual(ir, 1e12, delta=1.0)

    def test_nan_pairs_are_dropped(self):
        pred = _rows([1.0, 2.0, float("nan"), 4.0])
        target = _rows([1.0, 2.0, 3.0, 4.0])
        ic, _ = section_rank_ic(pred, target, ["s"], min_names=3)
        self.assertAlmostEqual(ic, 1.0, places=12)

    def test_zero_variance_section_is_skipped(self):
        pred = _rows([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0])
        target = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        ic, _ = section_rank_ic(pred, target, ["flat", "ok"], min_names=4)
        self.assertAlmostEqual(ic, 1.0, places=12)

    def test_no_valid_section_returns_nan(self):
        pred = _rows([1.0, 2.0])
        target = _rows([1.0, 2.0])
        ic, ir = section_rank_ic(pred, target, ["s"], min_names=3)
        self.assertTrue(math.isnan(ic))
        self.assertTrue(math.isnan(ir))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            section_rank_ic(_rows([1.0, 2.0, 3.0, float("nan")]), _rows([1.0, 2.0, 3.0]),
                            ["s"], min_names=2)


@requires_numpy
class TurnoverTest(unittest.TestCase):
    def test_unchanged_ranks_mean_zero(self):
        self.assertAlmostEqual(turnover(_rows([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])), 0.0)

    def test_reversed_ranks(self):
        self.assertAlmostEqual(turnover(_rows([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])), 0.5)

    def test_mean_over_adjacent_pairs(self):
        scores = _rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(turnover(scores), 0.25)

    def test_single_section_is_nan(self):
        self.assertTrue(math.isnan(turnover(_rows([1.0, 2.0, 3.0]))))

    def test_pairs_without_two_common_names_are_skipped(self):
        scores = _rows([1.0, float("nan"), float("nan")], [float("nan"), 2.0, float("nan")])
        self.assertTrue(math.isnan(turnover(scores)))

    def test_pair_uses_only_names_finite_in_both_rows(self):
        scores = _rows([1.0, 2.0, float("nan"), 4.0], [1.0, 3.0, 4.0, float("nan")])
        self.assertAlmostEqual(turnover(scores), 0.0)

    def test_two_common_names_are_enough(self):
        scores = _rows([1.0, 2.0], [2.0, 1.0])
        self.assertAlmostEqual(turnover(scores), 0.5)

    def test_small_pair_is_skipped_but_later_pair_counted(self):
        scores = _rows([1.0, 2.0, float("nan")],
                       [float("nan"), 3.0, 4.0],
                       [2.0, 1.0, 5.0])
        self.assertTrue(math.isnan(turnover(scores[:2])))
        self.assertAlmostEqual(turnover(scores), 0.0)


class SharedSmoothingTest(unittest.TestCase):
    def test_training_and_inference_share_one_implementation(self):
        self.assertIs(training.smooth_scores, smooth_scores)
        self.assertIs(inference.smooth_scores, smooth_scores)

    @requires_numpy
    def test_smooth_scores_matches_adjacent_section_rule(self):
        scores = _rows([1.0, float("nan")], [3.0, 4.0], [5.0, 8.0])
        got = smooth_scores(scores, 0.25)
        np.testing.assert_allclose(got[0], scores[0])
        np.testing.assert_allclose(got[1], [2.5, 4.0])
        np.testing.assert_allclose(got[2], [4.5, 7.0])
        np.testing.assert_allclose(scores[1], [3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
