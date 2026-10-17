import sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/aiuser/work/jinyi-cup")
from e2e_model import load_weights
from e2e_pipeline import predict_factor
from submission_main import cross_section_ranks
from _dev_datasources import DEV_DATASOURCES

X = np.load("artifacts/ds/X.npy", mmap_mode="r")
times = np.load("artifacts/ds/times.npy")
insts = np.load("artifacts/ds/insts.npy")
sec_t = pd.to_datetime(np.load("artifacts/ds/sec_times.npy"))
sec_tidx = np.searchsorted(times, np.array(sec_t), side="right") - 1
L = 8
sd, ed = "2022-01-04 00:00:00", "2022-01-14 23:59:59"
t0 = time.time()
pf = predict_factor(dict(DEV_DATASOURCES), sd, ed, "/tmp/transformer_model.json")
print("predict_factor rows %d sections %d %.0fs" % (len(pf), pf["date"].nunique(), time.time() - t0), flush=True)

models, _ = load_weights("/tmp/transformer_model.json")
dev = torch.device("cuda")
for m in models:
    m.to(dev)
sel = np.where((sec_t >= sd) & (sec_t <= ed) & (sec_tidx >= L - 1))[0]
cache = {}
with torch.no_grad():
    for i in sel:
        t = int(sec_tidx[i])
        x = np.ascontiguousarray(X[t - L + 1:t + 1].transpose(1, 0, 2))
        xt = torch.from_numpy(x).to(dev)
        acc = np.mean([m(xt).cpu().numpy() for m in models], axis=0)
        cache[sec_t[i]] = cross_section_ranks(np.asarray([acc]))[0]

chk = []
for dt_, grp in pf.groupby("date"):
    ref = cache.get(dt_)
    if ref is None:
        continue
    j = np.where(insts == grp["instrument"].to_numpy()[:, None])[1] if False else None
    idx = pd.Series(np.arange(len(insts)), index=insts).reindex(grp["instrument"]).to_numpy()
    ok = ~pd.isna(idx)
    chk.append(np.corrcoef(grp["factor"].to_numpy()[ok], ref[idx[ok].astype(int)])[0, 1])
chk = np.array(chk)
print("对齐检查 sections=%d meanCorr=%.6f minCorr=%.6f" % (len(chk), np.nanmean(chk), np.nanmin(chk)), flush=True)
