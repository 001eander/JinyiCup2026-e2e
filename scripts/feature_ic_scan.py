import json, numpy as np, pandas as pd
X = np.load("artifacts/ds/X.npy", mmap_mode="r")
Y = np.load("artifacts/ds/Y.npy")
sec_t = pd.to_datetime(np.load("artifacts/ds/sec_times.npy"))
st = np.load("artifacts/ds/sec_tidx.npy")
feats = json.load(open("artifacts/ds/feats.json"))
print("sec_tidx dtype", st.dtype, "nan", int(np.isnan(st).sum()), "of", len(st), flush=True)
va = np.where((sec_t >= "2022-01-01") & (sec_t <= "2022-03-01") & np.isfinite(st) & (st >= 8))[0]
print("val sections", len(va), flush=True)
res = {}
for fi, name in enumerate(feats):
    ics = []
    for t in va:
        x = X[int(st[t]), :, fi]
        y = Y[t]
        ok = np.isfinite(y)
        if ok.sum() < 50:
            continue
        p = pd.Series(x[ok]).rank().to_numpy()
        q = pd.Series(y[ok]).rank().to_numpy()
        if p.std() < 1e-9:
            continue
        ics.append(np.corrcoef(p, q)[0, 1])
    res[name] = float(np.mean(ics))
for k, v in sorted(res.items(), key=lambda kv: -abs(kv[1]))[:15]:
    print("%-12s IC=%+.5f" % (k, v), flush=True)
