import argparse, json, time, numpy as np, pandas as pd, torch
from torch import nn

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=8)
p.add_argument("--d", type=int, default=96)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--drop", type=float, default=0.1)
p.add_argument("--w_mse", type=float, default=0.5)
p.add_argument("--w_to", type=float, default=0.0)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--seeds", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--ksec", type=int, default=8)
p.add_argument("--steps", type=int, default=500)
p.add_argument("--tag", type=str, default="v4")
a = p.parse_args()
print("config", vars(a), flush=True)

X = np.load("/tmp/ds/X.npy", mmap_mode="r")
Y = np.load("/tmp/ds/Y.npy")
sec_t = pd.to_datetime(np.load("/tmp/ds/sec_times.npy"))
times_arr = np.load("/tmp/ds/times.npy")
sec_tidx = np.searchsorted(times_arr, np.array(sec_t), side="right") - 1
T, N, F = X.shape
print("X", X.shape, "Y", Y.shape, flush=True)

tr_sec = np.where((sec_t >= "2020-01-01") & (sec_t < "2022-01-01") & (sec_tidx >= a.L - 1))[0]
va_sec = np.where((sec_t >= "2022-01-01") & (sec_t <= "2022-03-01") & (sec_tidx >= a.L - 1))[0]
print("train sections", len(tr_sec), "valid", len(va_sec), flush=True)
tr_sub = tr_sec[np.linspace(0, len(tr_sec) - 1, 40).astype(int)]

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

def window(t):
    ti = int(sec_tidx[t])
    return np.ascontiguousarray(X[ti - a.L + 1:ti + 1].transpose(1, 0, 2))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(F, a.d)
        self.pos = nn.Parameter(torch.zeros(1, a.L, a.d))
        layer = nn.TransformerEncoderLayer(a.d, 4, a.d * 2, a.drop, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, a.layers)
        self.head = nn.Sequential(nn.LayerNorm(a.d), nn.Linear(a.d, 1))
        self.tid = nn.Embedding(8, a.d)
        self.register_buffer("mean", torch.zeros(1, 1, F))
        self.register_buffer("std", torch.ones(1, 1, F))
    def forward(self, x, tid=None):
        shp = x.shape
        if x.dim() == 4:
            x = x.reshape(-1, shp[-2], shp[-1])
        h = self.enc(self.proj(x) + self.pos).mean(1)
        if tid is not None:
            h = h + self.tid(tid.reshape(-1))
        out = self.head(h).squeeze(-1)
        if len(shp) == 4:
            out = out.view(shp[0], shp[1])
        return out

SEC_TOD = [t.strftime("%H:%M") for t in pd.to_datetime([f"2000-01-01 {h}" for h in ("09:30","10:00","10:30","11:00","11:30","13:30","14:00","14:30")])]
sec_tod = np.array([SEC_TOD.index(t.strftime("%H:%M")) if t.strftime("%H:%M") in SEC_TOD else 0 for t in sec_t])
dev = torch.device("cuda")
def sec_tensors(t):
    tid = torch.full((N,), int(sec_tod[t]), dtype=torch.long, device=dev)
    x = torch.from_numpy(window(t)).to(dev, non_blocking=True)
    r = torch.from_numpy(Yr[t]).to(dev)
    z = torch.from_numpy(Yz[t]).to(dev)
    m = torch.isfinite(r)
    return x, torch.nan_to_num(r), torch.nan_to_num(z), m, tid

def evaluate(model, secs):
    model.eval()
    preds = []
    with torch.no_grad():
        for t in secs:
            x, _, _, _, tid = sec_tensors(t)
            preds.append(model(x, tid).cpu().numpy())
    P = np.stack(preds)
    ics = []
    for j, t in enumerate(secs):
        ok = np.isfinite(Yr[t])
        if ok.sum() < 50:
            continue
        p = pd.Series(P[j][ok]).rank().to_numpy()
        y = pd.Series(Yr[t][ok]).rank().to_numpy()
        ics.append(np.corrcoef(p, y)[0, 1])
    ics = np.array(ics)
    R = pd.DataFrame({i: pd.Series(P[j]).rank(pct=True) for j, i in enumerate(range(len(secs)))})
    turn = float(np.nanmean(np.abs(np.diff(R.to_numpy(), axis=0))))
    return float(ics.mean()), float(ics.mean() / (ics.std() + 1e-12)), turn, P

def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * a.steps)
    chunk_starts = np.arange(len(tr_sec) - a.ksec)
    best = (-9, None)
    for ep in range(a.epochs):
        model.train()
        rng = np.random.default_rng(seed * 100 + ep)
        starts = rng.choice(chunk_starts, size=min(a.steps, len(chunk_starts)), replace=False)
        tot = 0.0
        for st in starts:
            secs = tr_sec[st:st + a.ksec]
            xs, rs, zs, ms, tids = [], [], [], [], []
            for t in secs:
                x, r, z, m, tid = sec_tensors(t)
                xs.append(x); rs.append(r); zs.append(z); ms.append(m); tids.append(tid)
            xs = torch.stack(xs); rs = torch.stack(rs); zs = torch.stack(zs); ms = torch.stack(ms)
            pred = model(xs, torch.stack(tids))  # [K, N]
            eps = 1e-6
            pc = pred - (pred * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
            yc = rs - (rs * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
            num = (pc * yc * ms).sum(1)
            den = (pc.pow(2) * ms).sum(1).sqrt() * (yc.pow(2) * ms).sum(1).sqrt() + eps
            icloss = (1 - num / den).mean()
            mseloss = ((pred - zs) ** 2 * ms).mean() / (ms.sum().clamp(min=1) / ms.numel())
            loss = icloss + a.w_mse * mseloss
            if a.w_to > 0 and a.ksec > 1:
                d = (pred[1:] - pred[:-1]).abs() * ms[1:]
                scale = pred.std(1, keepdim=True).clamp(min=1e-6)
                loss = loss + a.w_to * (d / scale[1:]).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss)
        m, ir, tn, _ = evaluate(model, va_sec)
        trm, trir, _, _ = evaluate(model, tr_sub)
        print("epoch %d loss %.4f | train IC %.4f | val IC %.4f IR %.3f turn %.4f" % (ep + 1, tot / len(starts), trm, m, ir, tn), flush=True)
        if ir > best[0]:
            best = (ir, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model

models = [train_one(s) for s in range(a.seeds)]
Ps = []
for m in models:
    _, _, _, P = evaluate(m, va_sec)
    Ps.append(P)
Pens = np.mean([pd.DataFrame(P).rank(pct=True).to_numpy() for P in Ps], axis=0)
ics = []
for j, t in enumerate(va_sec):
    ok = np.isfinite(Yr[t])
    p = pd.Series(Pens[j][ok]).rank().to_numpy()
    y = pd.Series(Yr[t][ok]).rank().to_numpy()
    ics.append(np.corrcoef(p, y)[0, 1])
ics = np.array(ics)
R = pd.DataFrame({i: pd.Series(Pens[j]).rank(pct=True) for j, i in enumerate(range(len(va_sec)))})
print("ENSEMBLE val IC %.4f IR %.3f turn %.4f n=%d" % (ics.mean(), ics.mean()/(ics.std()+1e-12), float(np.nanmean(np.abs(np.diff(R.to_numpy(), axis=0)))), len(ics)), flush=True)

insts = np.load("/tmp/ds/insts.npy")
rows = []
for j, t in enumerate(va_sec):
    st = sec_t[t]
    for i in range(N):
        if np.isfinite(Y[t, i]) or True:
            rows.append((st, insts[i], Pens[j][i]))
f = pd.DataFrame(rows, columns=["date", "instrument", "factor"])
f.to_csv("/tmp/factor_%s.csv" % a.tag, index=False)
print("saved /tmp/factor_%s.csv rows %d sections %d" % (a.tag, len(f), f["date"].nunique()), flush=True)
