"""端到端序列模型: 未来 30 分钟 VWAP 收益预测。

设计
----
输入   每根 30 分钟 bar 的 58 维标量。全部由原始字段做最小变换得到 (相对 close 归一、
       比率、水平差), 不做人工因子挑选。
归一化 每个时点对所有特征做横截面标准化, 消除量纲与市场共同成分。
模型   Linear -> 位置编码 -> TransformerEncoder -> mean pool -> head, 与官方 demo 同构。
目标   截面 rank 后的 IC 损失 + 截面 z-score 的 MSE。
输出   每个截面的分数, 截面内可比。

数据来源
--------
优先使用 datasources 里的 30 分钟表; 若只注入了 1 分钟表, 则由 1 分钟 bar 聚合出
30 分钟截面 (按 section 结束时刻切窗), 保证与训练时的特征口径一致。
"""

import json

import numpy as np
import pandas as pd
import torch
from torch import nn

SEQ_LEN = 8  # 每只票回看的 30 分钟 bar 数
D_MODEL = 64
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.2
W_MSE = 1.0
W_TO = 0.3
EPOCHS = 8
STEPS_PER_EPOCH = 400
K_SEC = 8
LR = 1e-3
SEEDS = (0, 1, 2)
TRAIN_START = "2020-01-01 00:00:00"
TRAIN_END = "2024-12-31 23:59:59"
SECTION_TIMES = ("09:30", "10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30")

SNAPSHOT_COLS = [
    "pre_close", "open", "high", "low", "close", "deal_number", "volume", "amount",
    "ask_price1", "ask_price2", "ask_price3", "ask_price4", "ask_price5",
    "bid_price1", "bid_price2", "bid_price3", "bid_price4", "bid_price5",
    "ask_volume1", "ask_volume2", "ask_volume3", "ask_volume4", "ask_volume5",
    "bid_volume1", "bid_volume2", "bid_volume3", "bid_volume4", "bid_volume5",
    "ask_num_orders1", "ask_num_orders2", "ask_num_orders3", "ask_num_orders4", "ask_num_orders5",
    "bid_num_orders1", "bid_num_orders2", "bid_num_orders3", "bid_num_orders4", "bid_num_orders5",
]

LEVELS = (1, 2, 3, 4, 5)


def feature_names():
    names = ["ret1", "r2", "r4", "r8", "rday", "gap", "hilo", "clv", "vwapdev", "vwappos"]
    for i in LEVELS:
        names += [f"bpx{i}", f"apx{i}", f"bvl{i}", f"avl{i}", f"bno{i}", f"ano{i}"]
    names += ["imb5", "oimb5", "imb5d", "oimb5d", "spread", "sprddev", "volr", "amtr",
              "volsr", "logvol", "logamt", "logtr", "avgtradesz", "depth", "cntdepth",
              "volsd", "relhigh", "rvol"]
    return names


FEATS = feature_names()


def _prev_mean(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(2, w)).mean())


def _prev_std(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(3, w)).std())


def _prev_mean_series(instruments, series, w):
    """对尚未并入表的 Series 计算按票的上一窗口滚动均值。"""
    tmp = pd.DataFrame({"instrument": np.asarray(instruments), "v": np.asarray(series, dtype=np.float64)})
    return tmp.groupby("instrument", sort=False)["v"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=min(2, w)).mean()).to_numpy()


def build_bar_features(bars: pd.DataFrame) -> pd.DataFrame:
    """把 30 分钟 bar 表转成特征表。

    逐列计算并立刻落成 float32, 避免同时驻留 dict/DataFrame 两份 float64 副本
    (6.4M 行 × 58 列的量级下这一步是主要的内存开销)。
    """
    cols = [c for c in ["date", "instrument"] + SNAPSHOT_COLS if c in bars.columns]
    b = bars[cols].sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    g = b.groupby("instrument", sort=False)
    out = pd.DataFrame({"date": b["date"].to_numpy(), "instrument": b["instrument"].to_numpy()})

    def add(name, values):
        out[name] = np.asarray(values, dtype=np.float32)

    c = b["close"]
    bvol = b[[f"bid_volume{i}" for i in LEVELS]].sum(axis=1)
    avol = b[[f"ask_volume{i}" for i in LEVELS]].sum(axis=1)
    bnum = b[[f"bid_num_orders{i}" for i in LEVELS]].sum(axis=1)
    anum = b[[f"ask_num_orders{i}" for i in LEVELS]].sum(axis=1)
    allv = bvol + avol + 1e-9
    alln = bnum + anum + 1e-9
    add("ret1", c / g["close"].shift(1) - 1)
    add("r2", c / g["close"].shift(2) - 1)
    add("r4", c / g["close"].shift(4) - 1)
    add("r8", c / g["close"].shift(8) - 1)
    add("rday", c / b["pre_close"] - 1)
    add("gap", b["open"] / b["pre_close"] - 1)
    add("hilo", (b["high"] - b["low"]) / c)
    add("clv", (b["close"] - b["low"]) / (b["high"] - b["low"] + 1e-9))
    vw = b["amount"] / b["volume"].replace(0, np.nan)
    add("vwapdev", c / vw - 1)
    add("vwappos", (c - vw) / (b["high"] - b["low"] + 1e-9))
    for i in LEVELS:
        add(f"bpx{i}", b[f"bid_price{i}"] / c - 1)
        add(f"apx{i}", b[f"ask_price{i}"] / c - 1)
        add(f"bvl{i}", b[f"bid_volume{i}"] / allv)
        add(f"avl{i}", b[f"ask_volume{i}"] / allv)
        add(f"bno{i}", b[f"bid_num_orders{i}"] / alln)
        add(f"ano{i}", b[f"ask_num_orders{i}"] / alln)
    imb5 = (bvol - avol) / allv
    oimb5 = (bnum - anum) / alln
    add("imb5", imb5)
    add("oimb5", oimb5)
    add("imb5d", imb5.to_numpy() - _prev_mean_series(b["instrument"], imb5, 8))
    add("oimb5d", oimb5.to_numpy() - _prev_mean_series(b["instrument"], oimb5, 8))
    spread = (b["ask_price1"] - b["bid_price1"]) / c
    add("spread", spread)
    add("sprddev", spread.to_numpy() - _prev_mean_series(b["instrument"], spread, 8))
    add("volr", b["volume"] / (_prev_mean(g, "volume", 8) + 1e-9))
    add("amtr", b["amount"] / (_prev_mean(g, "amount", 8) + 1e-9))
    add("volsr", b["volume"] / (g["volume"].shift(1) + 1e-9))
    add("logvol", np.log1p(b["volume"]))
    add("logamt", np.log1p(b["amount"]))
    add("logtr", np.log1p(b["deal_number"]))
    add("avgtradesz", (b["amount"] / b["deal_number"].replace(0, np.nan))
        / (_prev_mean(g, "amount", 8) / _prev_mean(g, "deal_number", 8) + 1e-9))
    add("depth", allv / (_prev_mean(g, "volume", 8) + 1e-9))
    add("cntdepth", alln / (_prev_mean(g, "volume", 8) + 1e-9))
    add("volsd", _prev_std(g, "close", 8) / c)
    add("relhigh", c / (g["close"].transform(lambda s: s.shift(1).rolling(8, min_periods=2).max()) + 1e-9))
    add("rvol", b["volume"] / (_prev_mean(g, "volume", 8) ** 2 + 1e-9))
    return out[["date", "instrument"] + FEATS]


def cs_normalize_per_time(arr: np.ndarray) -> np.ndarray:
    """arr: [T, N, F] -> 每个时点按股票做横截面标准化。"""
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    out = (arr - mu) / (sd + 1e-6)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class SeqModel(nn.Module):
    def __init__(self, n_feat=len(FEATS), seq_len=SEQ_LEN, d_model=D_MODEL,
                 nhead=N_HEAD, nlayers=N_LAYER, dropout=DROPOUT):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, seq_len=seq_len, d_model=d_model,
                        nhead=nhead, nlayers=nlayers, dropout=dropout)
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        shp = x.shape
        if x.dim() == 4:
            x = x.reshape(-1, shp[-2], shp[-1])
        h = self.enc(self.proj(x) + self.pos).mean(dim=1)
        out = self.head(h).squeeze(-1)
        if len(shp) == 4:
            out = out.view(shp[0], shp[1])
        return out


def save_weights(models, path, extra=None):
    """把集成里每个模型的 state_dict 存成 JSON 文本。"""
    payload = {"models": [], "feats": FEATS, "seq_len": SEQ_LEN,
               "section_times": list(SECTION_TIMES), "extra": extra or {}}
    for m in models:
        sd = {}
        for k, v in m.state_dict().items():
            t = v.detach().cpu()
            sd[k] = {"dtype": str(t.dtype).replace("torch.", ""),
                     "shape": list(t.shape),
                     "data": np.round(t.reshape(-1).numpy(), 6).tolist()}
        payload["models"].append({"cfg": m.cfg, "state_dict": sd})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return path


def load_weights(path, map_location="cpu"):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    models = []
    for item in payload["models"]:
        m = SeqModel(**item["cfg"])
        sd = {}
        for k, meta in item["state_dict"].items():
            t = torch.tensor(meta["data"], dtype=getattr(torch, meta["dtype"]))
            sd[k] = t.reshape(meta["shape"]).to(map_location)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, payload
