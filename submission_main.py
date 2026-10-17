"""提交入口。

三条约束 (对应 docs/adr/):

- 平台加载随包提交的 checkpoint 后只做推理, 从不重训 (ADR-0005)。
- 因子列名是 `factor`, 不是规则页写的 `score` (ADR-0004)。
- 包内 `datasources` 是唯一的行情数据来源, 不回退到任何写死的行情表 (ADR-0002)。
"""

import numpy as np
import pandas as pd

# ==== 7. 指标 ====
# 训练、schema 探针和特征扫描共用这一份实现; 1-6 段由后续 ticket 补齐,
# 段号先按设计文档固定, 避免后面整体重排。


def _section_matrix(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是 [section, 股票] 的二维数组, 收到形状 {arr.shape}")
    return arr


def _pct_ranks(values):
    """横截面百分位 rank, 平移到 [-0.5, 0.5]。"""
    return pd.Series(np.asarray(values, dtype=np.float64)).rank(pct=True).to_numpy() - 0.5


def cross_section_ranks(target, min_names=50):
    """逐 section 的横截面百分位 rank, float32 [S, N]。

    每行只在有限值上排序并平移到 [-0.5, 0.5]; 有限值少于 `min_names` 的行
    整行保持 NaN, 无效位置也保持 NaN。
    """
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
    """逐 section 的 rank IC 均值与 IC_IR。

    每个 section 取 pred 与 target 都有限的股票, 少于 `min_names` 只时跳过;
    IC 是两份掩码向量的 rank 的 Pearson 相关 (等价于 Spearman)。方差为 0 的
    section 没有相关系数, 同样跳过。IC_IR = 均值 / (总体标准差 + 1e-12),
    没有任何有效 section 时返回 (nan, nan)。

    `sections` 只作为日志标签, 与 pred 的行一一对应, 不参与计算。
    """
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
    """相邻 section 之间横截面百分位排名的平均绝对变化。

    每对相邻 section 只取两行都有限的股票, 少于 2 只的配对跳过; 返回所有
    有效配对的均值, 没有有效配对时返回 nan。只用于记录, 不参与 epoch 选择。
    """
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


def main(datasources, start_date, end_date):
    """加载提交的 checkpoint, 在注入的区间上推理出因子。"""
    # 延迟导入: e2e_pipeline 在模块级 import 本模块的指标, 这里反向 import 会成环。
    from e2e_pipeline import MODEL_PATH, predict_factor

    return predict_factor(datasources, start_date, end_date, MODEL_PATH)


def train_and_save(*args, **kwargs):
    """过渡 shim: ticket 8 之前转发到 e2e_pipeline 的训练入口。"""
    from e2e_pipeline import train_and_save as legacy_train_and_save

    return legacy_train_and_save(*args, **kwargs)


if __name__ == "__main__":
    import os

    from bigmodule import M

    # 本地冒烟: 通过环境变量提供表名, 例如
    #   JYC_BAR1M_TABLE=... JYC_INSTRUMENTS_TABLE=... python submission_main.py
    datasources = {
        key: os.environ[f"JYC_{key.upper()}_TABLE"]
        for key in ("bar30m", "bar1m", "instruments", "vwap")
        if os.environ.get(f"JYC_{key.upper()}_TABLE")
    }
    factor_data = main(datasources, "2022-01-01 00:00:00", "2022-03-01 23:59:59")
    print(factor_data.head())
    M.jyc_eval._latest(factor_data=factor_data, show=True)
