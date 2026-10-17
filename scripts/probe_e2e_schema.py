"""用 e2e 裁剪表 (28 列, 只有 instrument_id) 跑真实提交路径, 对比全字段表结果。

只在容器里跑:
    python -u scripts/probe_e2e_schema.py
"""

import os
import sys

import dai
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from e2e_pipeline import MODEL_PATH, predict_factor  # noqa: E402
from submission_main import section_rank_ic  # noqa: E402

START = "2022-01-01 00:00:00"
END = "2022-03-01 23:59:59"
SHORT_START = "2022-01-04 00:00:00"
SHORT_END = "2022-02-28 23:59:59"
INST_TABLE = "cpt_jyc_2026_instruments"
VWAP_TABLE = "cpt_jyc_2026_vwap"


def rank_ic(factor, label):
    """按 submission_main.section_rank_ic 的口径报告 IC 与 IC_IR。"""
    f = factor.copy()
    f["date"] = pd.to_datetime(f["date"])
    lb = label.copy()
    lb["date"] = pd.to_datetime(lb["date"])
    m = f.merge(lb, on=["date", "instrument"], how="inner")
    m = m.drop_duplicates(["date", "instrument"])
    p = m.pivot(index="date", columns="instrument", values="factor")
    t = m.pivot(index="date", columns="instrument", values="vwap_return")
    t = t.reindex(index=p.index, columns=p.columns)
    ic, ir = section_rank_ic(p.to_numpy(), t.to_numpy(), p.index.to_numpy())
    return float(ic), float(ir), len(m)


def labels(sd, ed, insts):
    return dai.query(f"SELECT date, instrument, vwap_return FROM {VWAP_TABLE}",
                     filters={"date": [sd, ed], "instrument": insts}).df()


def main():
    # 1) 30 分钟 e2e 表: 走 load_bars 的 30m 分支
    ds30 = {"bar30m": "cpt_jyc_2026_e2e_bar30m",
            "bar1m": "cpt_jyc_2026_e2e_bar1m",
            "instruments": INST_TABLE}
    fac30 = predict_factor(ds30, START, END, MODEL_PATH)
    insts = sorted(fac30["instrument"].unique().tolist())
    print("e2e-30m factor", fac30.shape, fac30["date"].nunique(), flush=True)
    print("e2e-30m IC", rank_ic(fac30, labels(START, END, insts)), flush=True)

    full_path = os.path.join(REPO, "artifacts", "factor_val_ens.csv")
    if os.path.exists(full_path):
        full = pd.read_csv(full_path)
        full = full[(full["date"] >= START) & (full["date"] <= END)]
        print("full factor", full.shape, full["date"].nunique(), flush=True)
        print("full IC", rank_ic(full, labels(START, END, insts)), flush=True)

    # 2) 只注入 1 分钟 e2e 表: 走 _agg_from_1m 分支, 用短区间控制内存
    ds1 = {"bar1m": "cpt_jyc_2026_e2e_bar1m", "instruments": INST_TABLE}
    fac1 = predict_factor(ds1, SHORT_START, SHORT_END, MODEL_PATH)
    insts1 = sorted(fac1["instrument"].unique().tolist())
    print("e2e-1m factor", fac1.shape, fac1["date"].nunique(), flush=True)
    print("e2e-1m IC", rank_ic(fac1, labels(SHORT_START, SHORT_END, insts1)), flush=True)

    # 3) 全字段 30 分钟表: 确认重构后原路径没有回归
    ds_full = {"bar30m": "cpt_jyc_2026_stock_bar30m",
               "bar1m": "cpt_jyc_2026_stock_bar1m",
               "instruments": INST_TABLE}
    fac_full = predict_factor(ds_full, SHORT_START, SHORT_END, MODEL_PATH)
    insts_full = sorted(fac_full["instrument"].unique().tolist())
    print("full-30m factor", fac_full.shape, fac_full["date"].nunique(), flush=True)
    print("full-30m IC", rank_ic(fac_full, labels(SHORT_START, SHORT_END, insts_full)), flush=True)


if __name__ == "__main__":
    main()
