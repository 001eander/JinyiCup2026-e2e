"""用 e2e 裁剪表 (28 列, 只有 instrument_id) 跑一遍推理, 对比全字段表的结果。

只在容器里跑:
    python -u scripts/probe_e2e_schema.py
"""

import json
import os
import sys

import dai
import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from e2e_model import SNAPSHOT_COLS  # noqa: E402
from e2e_pipeline import (HP, MODEL_PATH, build_tensor, load_weights,  # noqa: E402
                          section_frame)

START = "2022-01-01 00:00:00"
END = "2022-03-01 23:59:59"
BUF_DAYS = 20
E2E_TABLE = "cpt_jyc_2026_e2e_bar30m"
INST_TABLE = "cpt_jyc_2026_instruments"
VWAP_TABLE = "cpt_jyc_2026_vwap"

PRICE_COLS = ["open", "high", "low", "close", "amount",
              "ask_price1", "ask_price2", "ask_price3",
              "bid_price1", "bid_price2", "bid_price3"]
REDUCED_COLS = ["adjust_factor", "open", "high", "low", "close", "deal_number",
                "volume", "amount",
                "ask_price1", "ask_price2", "ask_price3",
                "bid_price1", "bid_price2", "bid_price3",
                "ask_volume1", "ask_volume2", "ask_volume3",
                "bid_volume1", "bid_volume2", "bid_volume3",
                "ask_num_orders1", "ask_num_orders2", "ask_num_orders3",
                "bid_num_orders1", "bid_num_orders2", "bid_num_orders3"]


def load_e2e(sd, ed, insts):
    mp = json.load(open(os.path.join(REPO, "instrument_map.json")))
    inv = {v: k for k, v in mp.items()}
    cols = ",".join(["date", "instrument_id"] + REDUCED_COLS)
    # DAI 的 filter 不支持 instrument_id, 只按日期过滤; e2e 表本身只含比赛股票池
    b = dai.query(f"SELECT {cols} FROM {E2E_TABLE}", filters={"date": [sd, ed]}).df()
    print("raw", b.shape, flush=True)
    b["instrument"] = b["instrument_id"].map(inv)
    b = b.dropna(subset=["instrument"])
    b = b[b["instrument"].isin(set(insts))]
    b["date"] = pd.to_datetime(b["date"])

    for c in PRICE_COLS:
        b[c] = b[c] / 100.0
        b.loc[b[c] < 0, c] = np.nan
    for c in ["volume", "deal_number"]:
        b.loc[b[c] < 0, c] = np.nan

    # 3 档补成 5 档: 价格沿用 3 档, 量与委托笔数在 3/4/5 档均分
    for side in ("ask", "bid"):
        for i in (4, 5):
            b[f"{side}_price{i}"] = b[f"{side}_price3"]
            b[f"{side}_volume{i}"] = b[f"{side}_volume3"] / 3.0
            b[f"{side}_num_orders{i}"] = b[f"{side}_num_orders3"] / 3.0
        b[f"{side}_volume3"] = b[f"{side}_volume3"] / 3.0
        b[f"{side}_num_orders3"] = b[f"{side}_num_orders3"] / 3.0

    # pre_close: 上一交易日最后一根 close, 按 adjust_factor 变化调整
    b = b.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    b["day"] = b["date"].dt.normalize()
    g = b.groupby("instrument", sort=False)
    b["prev_close"] = g["close"].shift(1)
    b["prev_adj"] = g["adjust_factor"].shift(1)
    first = b.groupby(["instrument", "day"], sort=False).head(1).index
    pre = pd.Series(np.nan, index=b.index)
    ratio = pd.Series(1.0, index=b.index)
    pre.loc[first] = b.loc[first, "prev_close"].to_numpy()
    ratio.loc[first] = (b.loc[first, "adjust_factor"] / b.loc[first, "prev_adj"]).to_numpy()
    pre = pre * ratio
    b["pre_close"] = pre.groupby([b["instrument"], b["day"]], sort=False).transform("ffill")
    b["pre_close"] = b["pre_close"].fillna(b["open"])
    return b[["date", "instrument"] + SNAPSHOT_COLS]


def predict(bars, sec, insts):
    X, sec, sec_tidx = build_tensor(bars, sec, insts)
    models, payload = load_weights(MODEL_PATH)
    L = payload.get("seq_len", HP["seq_len"])
    dates = pd.to_datetime(sec["date"])
    uniq = pd.Index(dates.unique())
    first_row = pd.Series(np.arange(len(sec)), index=dates).groupby(level=0).first()
    sec_bar = sec_tidx[first_row.reindex(uniq).to_numpy().astype(int)]
    valid = np.isfinite(sec_bar) & (sec_bar >= L - 1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models:
        m.to(dev)
    scores = np.full((len(uniq), len(insts)), np.nan, dtype=np.float64)
    for k in np.where(valid)[0]:
        t = int(sec_bar[k])
        x = np.ascontiguousarray(X[t - L + 1:t + 1].transpose(1, 0, 2))
        xt = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            acc = np.zeros(len(insts), dtype=np.float64)
            for m in models:
                acc += m(xt).cpu().numpy()
        scores[k] = pd.Series(acc / len(models)).rank(pct=True).to_numpy()
    dmap = pd.Series(np.arange(len(uniq)), index=uniq)
    ii = pd.Series(np.arange(len(insts)), index=insts)
    d_row = dmap.reindex(dates).to_numpy()
    i_row = ii.reindex(sec["instrument"]).to_numpy()
    keep = np.isfinite(d_row) & np.isfinite(i_row)
    d_ok = d_row[keep].astype(int)
    i_ok = i_row[keep].astype(int)
    vals = scores[d_ok, i_ok]
    good = np.isfinite(vals)
    out = pd.DataFrame({"date": dates.to_numpy()[keep][good],
                        "instrument": sec["instrument"].to_numpy()[keep][good],
                        "factor": vals[good]})
    return out.drop_duplicates(["date", "instrument"])


def rank_ic(factor, label):
    f = factor.copy()
    f["date"] = pd.to_datetime(f["date"])
    lb = label.copy()
    lb["date"] = pd.to_datetime(lb["date"])
    m = f.merge(lb, on=["date", "instrument"], how="inner")
    ics = []
    for _, g in m.groupby("date"):
        if len(g) < 50:
            continue
        ics.append(g["factor"].corr(g["vwap_return"], method="spearman"))
    ics = np.array(ics)
    return float(np.nanmean(ics)), float(np.nanmean(ics) / (np.nanstd(ics) + 1e-12)), len(ics), len(m)


def main():
    ds = {"instruments": INST_TABLE}
    insts = sorted(section_frame(ds, START, END, None)["instrument"].unique().tolist())
    sec = section_frame(ds, START, END, insts)
    buf = (pd.Timestamp(START) - pd.Timedelta(days=BUF_DAYS)).strftime("%Y-%m-%d")
    bars = load_e2e(buf, END, insts)
    print("bars", bars.shape, "insts", len(insts), flush=True)
    fac = predict(bars, sec, insts)
    print("e2e factor", fac.shape, fac["date"].nunique(), flush=True)
    lb = dai.query(f"SELECT date, instrument, vwap_return FROM {VWAP_TABLE}",
                   filters={"date": [START, END], "instrument": insts}).df()
    print("e2e IC", rank_ic(fac, lb), flush=True)

    full_path = os.path.join(REPO, "artifacts", "factor_val_ens.csv")
    if os.path.exists(full_path):
        full = pd.read_csv(full_path)
        full = full[(full["date"] >= START) & (full["date"] <= END)]
        print("full factor", full.shape, full["date"].nunique(), flush=True)
        print("full IC", rank_ic(full, lb), flush=True)


if __name__ == "__main__":
    main()
