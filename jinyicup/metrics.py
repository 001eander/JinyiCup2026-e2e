"""截面指标、集成排名与训练/推理共享分数平滑。"""

import numpy as np
import pandas as pd


def _section_matrix(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是 [section, 股票] 的二维数组, 收到形状 {arr.shape}")
    return arr


def _pct_ranks(values):
    return pd.Series(np.asarray(values, dtype=np.float64)).rank(pct=True).to_numpy() - 0.5


def cross_section_ranks(target, min_names=50):
    """逐 section 的横截面百分位 rank, float32 [S, N]。"""
    t = _section_matrix(target, "target")
    out = np.full(t.shape, np.nan, dtype=np.float32)
    for i in range(t.shape[0]):
        ok = np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        out[i, ok] = _pct_ranks(t[i][ok]).astype(np.float32)
    return out


def cross_section_zscores(target, min_names=50):
    """与 rank 同一掩码下的横截面 z-score (总体标准差), float32 [S, N]。"""
    t = _section_matrix(target, "target")
    out = np.full(t.shape, np.nan, dtype=np.float32)
    for i in range(t.shape[0]):
        ok = np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        v = t[i][ok]
        out[i, ok] = ((v - v.mean()) / (v.std() + 1e-12)).astype(np.float32)
    return out


def section_rank_ic(pred, target, sections, min_names=50):
    """逐 section 的 rank IC 均值与 IC_IR。"""
    p = _section_matrix(pred, "pred")
    t = _section_matrix(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"pred {p.shape} 与 target {t.shape} 形状不一致")
    if sections is not None and len(sections) != p.shape[0]:
        raise ValueError(f"sections 长度 {len(sections)} 与 pred 行数 {p.shape[0]} 不一致")

    ics = []
    for i in range(p.shape[0]):
        ok = np.isfinite(p[i]) & np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        a = _pct_ranks(p[i][ok])
        b = _pct_ranks(t[i][ok])
        sa, sb = a.std(), b.std()
        if sa < 1e-12 or sb < 1e-12:
            continue
        ics.append(float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)))
    if not ics:
        return float("nan"), float("nan")
    arr = np.asarray(ics, dtype=np.float64)
    return float(arr.mean()), float(arr.mean() / (arr.std() + 1e-12))


def turnover(scores):
    """相邻 section 之间横截面百分位排名的平均绝对变化。"""
    s = _section_matrix(scores, "scores")
    changes = []
    for i in range(s.shape[0] - 1):
        ok = np.isfinite(s[i]) & np.isfinite(s[i + 1])
        if ok.sum() < 2:
            continue
        changes.append(float(np.abs(_pct_ranks(s[i][ok]) - _pct_ranks(s[i + 1][ok])).mean()))
    if not changes:
        return float("nan")
    return float(np.mean(changes))


def rank_average(preds, min_names=1):
    """按 section 对各模型的预测做百分位 rank 再平均。"""
    arrs = [np.asarray(p, dtype=np.float64) for p in preds]
    if not arrs:
        raise ValueError("rank_average 至少需要一个模型的预测")
    acc = np.zeros(arrs[0].shape, dtype=np.float64)
    for p in arrs:
        acc += cross_section_ranks(p, min_names=min_names)
    return acc / len(arrs)


def smooth_scores(scores, smooth_w):
    """按 (1-w):w 混合相邻截面; 任一侧非有限时保留当前值。"""
    out = np.array(scores, copy=True)
    if smooth_w > 0.0:
        prev, cur = out[:-1], out[1:]
        both = np.isfinite(prev) & np.isfinite(cur)
        out[1:] = np.where(both, (1.0 - smooth_w) * cur + smooth_w * prev, cur)
    return out
