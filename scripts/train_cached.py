"""用缓存好的截面张量训练端到端模型, 并导出提交用的 JSON 权重。

与 e2e_pipeline.train_and_save 共用同一个模型与损失; 区别只是数据来自缓存张量,
便于在开发环境里快速迭代。权重格式与 e2e_model.load_weights 完全一致。
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import os  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2e_model import SEQ_LEN, SeqModel, save_weights  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(REPO, "artifacts")

p = argparse.ArgumentParser()
p.add_argument("--tensor_dir", type=str, default=os.path.join(ARTIFACTS, "ds"))
p.add_argument("--L", type=int, default=SEQ_LEN)
p.add_argument("--d", type=int, default=64)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--w_mse", type=float, default=1.0)
p.add_argument("--w_to", type=float, default=0.3)
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--ksec", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seeds", type=str, default="0,1,2")
p.add_argument("--out", type=str, default=os.path.join(REPO, "transformer_model.json"))
p.add_argument("--factor_csv", type=str, default=os.path.join(ARTIFACTS, "factor_val.csv"))
p.add_argument("--val_start", type=str, default="2022-01-01")
p.add_argument("--val_end", type=str, default="2022-03-01")
a = p.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
print("config", vars(a), flush=True)

X = np.load(os.path.join(a.tensor_dir, "X.npy"), mmap_mode="r")
Y = np.load(os.path.join(a.tensor_dir, "Y.npy"))
times = np.load(os.path.join(a.tensor_dir, "times.npy"))
insts = np.load(os.path.join(a.tensor_dir, "insts.npy"))
sec_t = pd.to_datetime(np.load(os.path.join(a.tensor_dir, "sec_times.npy")))
sec_tidx = np.searchsorted(times, np.array(sec_t), side="right") - 1
T, N, F = X.shape
print("X", X.shape, flush=True)

valid = (sec_tidx >= a.L - 1)
tr = np.where(valid & (sec_t < a.val_start))[0]
va = np.where(valid & (sec_t >= a.val_start) & (sec_t <= a.val_end))[0]
tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)]
print("train", len(tr), "valid", len(va), flush=True)

Yr = np.full_like(Y, np.nan)
Yz = np.full_like(Y, np.nan)
for i in range(Y.shape[0]):
    row = Y[i]
    ok = np.isfinite(row)
    if ok.sum() < 50:
        continue
    r = row[ok]
    Yz[i, ok] = (r - r.mean()) / (r.std() + 1e-12)
    Yr[i, ok] = pd.Series(r).rank(pct=True).to_numpy() - 0.5

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensors(i):
    t = int(sec_tidx[i])
    x = np.ascontiguousarray(X[t - a.L + 1:t + 1].transpose(1, 0, 2))
    r = torch.from_numpy(Yr[i]).to(dev)
    z = torch.from_numpy(Yz[i]).to(dev)
    return torch.from_numpy(x).to(dev), torch.nan_to_num(r), torch.nan_to_num(z), torch.isfinite(r)


def evaluate(model, secs):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in secs:
            x, _, _, _ = tensors(i)
            preds.append(model(x).cpu().numpy())
    P = np.stack(preds)
    ics = []
    for j, i in enumerate(secs):
        ok = np.isfinite(Yr[i])
        if ok.sum() < 50:
            continue
        pp = pd.Series(P[j][ok]).rank().to_numpy()
        yy = pd.Series(Yr[i][ok]).rank().to_numpy()
        ics.append(np.corrcoef(pp, yy)[0, 1])
    ics = np.array(ics)
    return float(ics.mean()), float(ics.mean() / (ics.std() + 1e-12)), P


models = []
for seed in seeds:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqModel(seq_len=a.L, d_model=a.d, nhead=4, nlayers=a.layers, dropout=a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * a.steps)
    starts = np.arange(len(tr) - a.ksec)
    best = (-9, None)
    for ep in range(a.epochs):
        model.train()
        rng = np.random.default_rng(seed * 100 + ep)
        pick = rng.choice(starts, size=min(a.steps, len(starts)), replace=False)
        tot = 0.0
        for st in pick:
            chunk = tr[st:st + a.ksec]
            xs, rs, zs, ms = zip(*[tensors(i) for i in chunk])
            xs = torch.stack(xs); rs = torch.stack(rs); zs = torch.stack(zs); ms = torch.stack(ms)
            pred = model(xs)
            pc = pred - (pred * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
            yc = rs - (rs * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
            num = (pc * yc * ms).sum(1)
            den = (pc.pow(2) * ms).sum(1).sqrt() * (yc.pow(2) * ms).sum(1).sqrt() + 1e-6
            loss = (1 - num / den).mean() + a.w_mse * ((pred - zs) ** 2 * ms).sum() / ms.sum().clamp(min=1)
            if a.w_to > 0 and a.ksec > 1:
                scale = pred.std(1, keepdim=True).clamp(min=1e-6)
                loss = loss + a.w_to * ((pred[1:] - pred[:-1]).abs() * ms[1:] / scale[1:]).sum() / ms[1:].sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss)
        ic, ir, _ = evaluate(model, va)
        tric, _, _ = evaluate(model, tr_sub)
        print("seed %d epoch %d loss %.4f trainIC %.4f valIC %.4f valIR %.3f" % (seed, ep + 1, tot / len(pick), tric, ic, ir), flush=True)
        if ir > best[0]:
            best = (ir, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    models.append(model)
    ic, ir, _ = evaluate(model, va)
    print("seed %d best valIC %.4f valIR %.3f" % (seed, ic, ir), flush=True)

ic, ir, P = evaluate(models[0], va)
mats = []
for m in models:
    _, _, Pm = evaluate(m, va)
    mats.append(pd.DataFrame(Pm).rank(pct=True).to_numpy())
Pens = np.mean(mats, axis=0)
ics = []
for j, i in enumerate(va):
    ok = np.isfinite(Yr[i])
    pp = pd.Series(Pens[j][ok]).rank().to_numpy()
    yy = pd.Series(Yr[i][ok]).rank().to_numpy()
    ics.append(np.corrcoef(pp, yy)[0, 1])
ics = np.array(ics)
print("ENSEMBLE valIC %.4f valIR %.3f n=%d" % (ics.mean(), ics.mean() / (ics.std() + 1e-12), len(ics)), flush=True)

save_weights(models, a.out, extra={"hp": {k: v for k, v in vars(a).items()}, "val_ic": float(ics.mean()),
                                   "val_ir": float(ics.mean() / (ics.std() + 1e-12))})
print("weights ->", a.out, flush=True)

rows = []
for j, i in enumerate(va):
    rows.append(pd.DataFrame({"date": sec_t[i], "instrument": insts, "factor": Pens[j]}))
f = pd.concat(rows, ignore_index=True)
f.to_csv(a.factor_csv, index=False)
print("factor ->", a.factor_csv, len(f), flush=True)
