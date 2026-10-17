"""端到端模型训练 (单一特征来源)。

张量由 e2e_pipeline.load_bars + build_tensor 构建, 与推理路径共用同一份特征实现,
因此训练时的输入分布与 predict_factor 完全一致。

用法:
  python scripts/train_e2e.py --train_end "2021-12-31 23:59:59" --val_start 2022-01-01 --val_end 2022-03-01
首次运行会构建并缓存张量到 --tensor_dir, 之后复用。
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2e_model import SEQ_LEN, SeqModel, save_weights  # noqa: E402
from e2e_pipeline import (build_tensor, load_bars, make_targets,  # noqa: E402
                          section_frame, _ranks, _table)
from _dev_datasources import DEV_DATASOURCES  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.path.join(REPO, "artifacts")

p = argparse.ArgumentParser()
p.add_argument("--tensor_dir", default=os.path.join(ARTIFACTS, "tensor"))
p.add_argument("--data_start", default="2020-01-01 00:00:00")
p.add_argument("--data_end", default="2022-12-31 23:59:59")
p.add_argument("--train_end", default="2021-12-31 23:59:59")
p.add_argument("--val_start", default="2022-01-01")
p.add_argument("--val_end", default="2022-03-01")
p.add_argument("--buffer_days", type=int, default=20)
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
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--out", default=os.path.join(REPO, "transformer_model.json"))
p.add_argument("--factor_csv", default=os.path.join(ARTIFACTS, "factor_val.csv"))
p.add_argument("--rebuild", action="store_true")
a = p.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
print("config", vars(a), flush=True)

os.makedirs(a.tensor_dir, exist_ok=True)
fX = os.path.join(a.tensor_dir, "X.npy")
if a.rebuild or not os.path.exists(fX):
    import dai  # noqa: E402
    from e2e_model import FEATS, build_bar_features, cs_normalize_per_time  # noqa: E402
    t0 = time.time()
    ds = dict(DEV_DATASOURCES)
    insts = sorted(section_frame(ds, a.data_start, a.data_end, None)["instrument"].unique().tolist())
    sec = section_frame(ds, a.data_start, a.data_end, insts)
    tq = dai.query(f"SELECT DISTINCT date FROM {_table(ds, 'bar30m')}",
                   filters={"date": [a.data_start, a.data_end]}).df()
    times = np.sort(np.asarray(pd.to_datetime(tq["date"]).unique()))
    tindex = pd.Series(np.arange(len(times)), index=pd.Index(times))
    print(f"insts {len(insts)} times {len(times)}", flush=True)
    X = np.lib.format.open_memmap(fX, mode="w+", dtype=np.float32,
                                  shape=(len(times), len(insts), len(FEATS)))
    ii = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    chunks = [(f"{y}-01-01 00:00:00", f"{y}-12-31 23:59:59") for y in range(2020, 2023)]
    # 标签先取 (此时内存干净), 再建特征张量, 避免在已占用大量页缓存时再拉大查询
    key = pd.MultiIndex.from_arrays([pd.to_datetime(sec["date"]), sec["instrument"]])
    pos = pd.Series(np.arange(len(sec)), index=key)
    Y = np.full((len(sec), len(insts)), np.nan, dtype=np.float32)
    for csd, ced in chunks:
        lb = dai.query(f"SELECT date, instrument, vwap_return FROM {_table(ds, 'vwap')}",
                       filters={"date": [csd, ced], "instrument": insts}).df()
        lb["date"] = pd.to_datetime(lb["date"])
        p = pos.reindex(pd.MultiIndex.from_arrays([lb["date"], lb["instrument"]])).to_numpy()
        k = ii.reindex(lb["instrument"]).to_numpy()
        ok = np.isfinite(p) & np.isfinite(k) & lb["vwap_return"].notna().to_numpy()
        Y[p[ok].astype(int), k[ok].astype(int)] = lb["vwap_return"].to_numpy()[ok].astype(np.float32)
        del lb
        print(f"labels {csd[:4]} -> {int(ok.sum())}", flush=True)
    for csd, ced in chunks:
        ced = min(pd.Timestamp(ced), pd.Timestamp(a.data_end)).strftime("%Y-%m-%d %H:%M:%S")
        if pd.Timestamp(csd) > pd.Timestamp(a.data_end):
            continue
        buf = (pd.Timestamp(csd) - pd.Timedelta(days=a.buffer_days)).strftime("%Y-%m-%d")
        bars, src = load_bars(ds, buf, ced, insts)
        feat = build_bar_features(bars)
        del bars
        fcols = feat[FEATS].to_numpy(dtype=np.float32)
        rows = feat["date"].map(tindex)
        cols = feat["instrument"].map(ii)
        del feat
        ok = rows.notna().to_numpy() & cols.notna().to_numpy()
        r = rows.to_numpy()[ok].astype(int)
        c = cols.to_numpy()[ok].astype(int)
        X[r, c, :] = fcols[ok]
        del fcols
        for lo in range(0, r.max() + 2, 512):
            hi = min(lo + 512, len(times))
            blk = X[lo:hi]
            mu = np.nanmean(blk, axis=1, keepdims=True)
            sd = np.nanstd(blk, axis=1, keepdims=True)
            blk -= mu
            blk /= (sd + 1e-6)
            np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        X.flush()
        print(f"chunk {csd[:4]} rows {len(r)} {time.time()-t0:.0f}s", flush=True)
    del X
    np.save(os.path.join(a.tensor_dir, "Y.npy"), Y)
    pd.to_datetime(sec["date"]).to_numpy().astype("datetime64[ns]").tofile(os.path.join(a.tensor_dir, "sec_t.npy"))
    np.save(os.path.join(a.tensor_dir, "insts.npy"), np.array(insts))
    np.save(os.path.join(a.tensor_dir, "sec_tidx.npy"),
            np.searchsorted(times, pd.to_datetime(sec["date"]).to_numpy(), side="right") - 1)
    print(f"tensor {len(times)}x{len(insts)}x{len(FEATS)} {time.time()-t0:.0f}s", flush=True)

X = np.load(fX, mmap_mode="r")
Y = np.load(os.path.join(a.tensor_dir, "Y.npy"))
insts = np.load(os.path.join(a.tensor_dir, "insts.npy"))
sec_t = pd.to_datetime(np.fromfile(os.path.join(a.tensor_dir, "sec_t.npy"), dtype="datetime64[ns]"))
sec_tidx = np.load(os.path.join(a.tensor_dir, "sec_tidx.npy"))
T, N, F = X.shape
print("X", X.shape, flush=True)

Yr, Yz = _ranks(Y)
valid = sec_tidx >= a.L - 1
tr = np.where(valid & (sec_t < a.train_end))[0]
va = np.where(valid & (sec_t >= a.val_start) & (sec_t <= a.val_end))[0]
tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)]
print("train", len(tr), "valid", len(va), flush=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tensors(i):
    t = int(sec_tidx[i])
    x = np.ascontiguousarray(X[t - a.L + 1:t + 1].transpose(1, 0, 2))
    r = torch.from_numpy(Yr[i]).to(dev)
    z = torch.from_numpy(Yz[i]).to(dev)
    return torch.from_numpy(x).to(dev), torch.nan_to_num(r), torch.nan_to_num(z), torch.isfinite(r)


def predict(model, secs):
    model.eval()
    out = []
    with torch.no_grad():
        for i in secs:
            x, _, _, _ = tensors(i)
            out.append(model(x).cpu().numpy())
    return np.stack(out)


def ic_ir(P, secs):
    ics = []
    for j, i in enumerate(secs):
        ok = np.isfinite(Yr[i])
        if ok.sum() < 50:
            continue
        pp = pd.Series(P[j][ok]).rank().to_numpy()
        yy = pd.Series(Yr[i][ok]).rank().to_numpy()
        ics.append(np.corrcoef(pp, yy)[0, 1])
    ics = np.array(ics)
    return float(ics.mean()), float(ics.mean() / (ics.std() + 1e-12))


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
        ic, ir = ic_ir(predict(model, va), va)
        tric, _ = ic_ir(predict(model, tr_sub), tr_sub)
        print("seed %d epoch %d loss %.4f trainIC %.4f valIC %.4f valIR %.3f" % (seed, ep + 1, tot / len(pick), tric, ic, ir), flush=True)
        if ir > best[0]:
            best = (ir, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    models.append(model)
    ic, ir = ic_ir(predict(model, va), va)
    print("seed %d best valIC %.4f valIR %.3f" % (seed, ic, ir), flush=True)

mats = [pd.DataFrame(predict(m, va)).rank(axis=1, pct=True).to_numpy() for m in models]
P = np.mean(mats, axis=0)
ic, ir = ic_ir(P, va)
print("ENSEMBLE valIC %.4f valIR %.3f n=%d" % (ic, ir, len(va)), flush=True)

save_weights(models, a.out, extra={"hp": {k: v for k, v in vars(a).items()}, "val_ic": ic, "val_ir": ir})
print("weights ->", a.out, os.path.getsize(a.out) / 1e6, "MB", flush=True)

rows = [pd.DataFrame({"date": sec_t[i], "instrument": insts, "factor": P[j]}) for j, i in enumerate(va)]
f = pd.concat(rows, ignore_index=True)
f.to_csv(a.factor_csv, index=False)
print("factor ->", a.factor_csv, len(f), flush=True)
