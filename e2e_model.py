"""端到端序列模型: 未来 30 分钟 VWAP 收益预测。

设计
----
输入   每根 30 分钟 bar 的 58 维标量。全部由原始字段做最小变换得到 (相对 close 归一、
       比率、水平差), 不做人工因子挑选。
归一化 每个时点对所有特征做横截面标准化, 消除量纲与市场共同成分。
模型   Linear -> 位置编码 -> TransformerEncoder -> mean pool -> head, 与官方 demo 同构。
目标   截面 rank 后的 IC 损失 + 截面 z-score 的 MSE。
输出   每个截面的分数, 截面内可比。

特征定义与 bar 数据路径在 submission_main; 这里只保留模型结构和权重读写。
"""

import json

import numpy as np
import torch
from torch import nn

from submission_main import FEATS, SECTION_TIMES, SNAPSHOT_COLS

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
