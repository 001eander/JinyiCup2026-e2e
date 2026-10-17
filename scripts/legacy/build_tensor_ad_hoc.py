import os, numpy as np, pandas as pd, dai, time
BASE = "cpt_jyc_2026"
SD, ED, BUF = "2020-01-01 00:00:00", "2022-12-31 23:59:59", "2019-11-01"

insts = sorted(dai.query("SELECT DISTINCT instrument FROM " + BASE + "_instruments", filters={"date": [SD, ED]}).df()["instrument"].tolist())
cols = ["date","instrument","pre_close","open","high","low","close","deal_number","volume","amount"]
cols += [f"ask_price{i}" for i in range(1,6)] + [f"bid_price{i}" for i in range(1,6)]
cols += [f"ask_volume{i}" for i in range(1,6)] + [f"bid_volume{i}" for i in range(1,6)]
cols += [f"ask_num_orders{i}" for i in range(1,6)] + [f"bid_num_orders{i}" for i in range(1,6)]
t0 = time.time()
b = dai.query("SELECT " + ",".join(cols) + " FROM " + BASE + "_stock_bar30m",
              filters={"date": [BUF, ED], "instrument": insts}).df()
b["date"] = pd.to_datetime(b["date"])
b = b.sort_values(["instrument","date"], kind="mergesort").reset_index(drop=True)
print("bars", len(b), "%.0fs" % (time.time()-t0), flush=True)

G = b.groupby("instrument", sort=False)
def sh(c, n): return G[c].shift(n)
def pm(c, w): return G[c].transform(lambda s: s.shift(1).rolling(w, min_periods=min(2,w)).mean())
def ps(c, w): return G[c].transform(lambda s: s.shift(1).rolling(w, min_periods=min(3,w)).std())
def rmax(c, w): return G[c].transform(lambda s: s.shift(1).rolling(w, min_periods=min(2,w)).max())

c = b["close"]
feat = {}
feat["ret1"] = c / sh("close",1) - 1
feat["r2"] = c / sh("close",2) - 1
feat["r4"] = c / sh("close",4) - 1
feat["r8"] = c / sh("close",8) - 1
feat["rday"] = c / b["pre_close"] - 1
feat["gap"] = b["open"] / b["pre_close"] - 1
feat["hilo"] = (b["high"] - b["low"]) / c
feat["clv"] = (b["close"] - b["low"]) / (b["high"] - b["low"] + 1e-9)
vw = b["amount"] / b["volume"].replace(0, np.nan)
feat["vwapdev"] = c / vw - 1
feat["vwappos"] = (c - vw) / (b["high"] - b["low"] + 1e-9)
bvol = b[[f"bid_volume{i}" for i in range(1,6)]].sum(axis=1)
avol = b[[f"ask_volume{i}" for i in range(1,6)]].sum(axis=1)
bnum = b[[f"bid_num_orders{i}" for i in range(1,6)]].sum(axis=1)
anum = b[[f"ask_num_orders{i}" for i in range(1,6)]].sum(axis=1)
alli = bvol + avol + 1e-9
alln = bnum + anum + 1e-9
for i in range(1,6):
    feat[f"bpx{i}"] = b[f"bid_price{i}"] / c - 1
    feat[f"apx{i}"] = b[f"ask_price{i}"] / c - 1
    feat[f"bvl{i}"] = b[f"bid_volume{i}"] / alli
    feat[f"avl{i}"] = b[f"ask_volume{i}"] / alli
    feat[f"bno{i}"] = b[f"bid_num_orders{i}"] / alln
    feat[f"ano{i}"] = b[f"ask_num_orders{i}"] / alln
feat["imb5"] = (bvol - avol) / alli
feat["oimb5"] = (bnum - anum) / alln
feat["imb5d"] = feat["imb5"] - pm("x_imb5", 8) if False else feat["imb5"] - feat["imb5"].groupby(b["instrument"], sort=False).transform(lambda s: s.shift(1).rolling(8, min_periods=2).mean())
feat["oimb5d"] = feat["oimb5"] - feat["oimb5"].groupby(b["instrument"], sort=False).transform(lambda s: s.shift(1).rolling(8, min_periods=2).mean())
feat["spread"] = (b["ask_price1"] - b["bid_price1"]) / c
feat["sprddev"] = feat["spread"] - feat["spread"].groupby(b["instrument"], sort=False).transform(lambda s: s.shift(1).rolling(8, min_periods=2).mean())
feat["volr"] = b["volume"] / (pm("volume",8) + 1e-9)
feat["amtr"] = b["amount"] / (pm("amount",8) + 1e-9)
feat["volsr"] = b["volume"] / (sh("volume",1) + 1e-9)
feat["logvol"] = np.log1p(b["volume"])
feat["logamt"] = np.log1p(b["amount"])
feat["logtr"] = np.log1p(b["deal_number"])
feat["avgtradesz"] = (b["amount"] / b["deal_number"].replace(0,np.nan)) / (pm("amount",8)/pm("deal_number",8) + 1e-9)
feat["depth"] = alli / (pm("volume",8) + 1e-9)
feat["cntdepth"] = alln / (pm("volume",8) + 1e-9)
feat["volsd"] = ps("close",8) / c
feat["relhigh"] = c / (rmax("close",8) + 1e-9)
feat["rvol"] = b["volume"] / (pm("volume",8)**2 + 1e-9)

FN = list(feat.keys())
Fm = np.stack([np.asarray(feat[k], dtype=np.float64) for k in FN], axis=1).astype(np.float32)
Fm[~np.isfinite(Fm)] = np.nan
print("feature matrix", Fm.shape, FN, flush=True)

times = pd.Index(np.sort(b["date"].unique()))
insts_arr = np.array(insts)
tidx = pd.Series(np.arange(len(times)), index=times)
iidx = pd.Series(np.arange(len(insts_arr)), index=insts_arr)
ri = b["date"].map(tidx).to_numpy()
ci = b["instrument"].map(iidx).to_numpy()
X = np.full((len(times), len(insts_arr), Fm.shape[1]), np.nan, dtype=np.float32)
X[ri, ci, :] = Fm
del Fm, feat
print("tensor", X.shape, "%.1f MB" % (X.nbytes/1e6), flush=True)

mu = np.nanmean(X, axis=1, keepdims=True)
sd = np.nanstd(X, axis=1, keepdims=True)
X = (X - mu) / (sd + 1e-6)
np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
print("normalized, %.0fs" % (time.time()-t0), flush=True)

lb = dai.query("SELECT date, instrument, vwap_return FROM " + BASE + "_vwap", filters={"date": [SD, ED]}).df()
lb["date"] = pd.to_datetime(lb["date"])
sec_times = np.sort(lb["date"].unique())
Y = np.full((len(sec_times), len(insts_arr)), np.nan, dtype=np.float32)
sid = pd.Series(np.arange(len(sec_times)), index=pd.Index(sec_times))
si = lb["date"].map(sid).to_numpy()
yi = lb["instrument"].map(iidx).to_numpy()
ok = pd.notna(yi)
Y[si[ok].astype(int), yi[ok].astype(int)] = lb["vwap_return"].to_numpy()[ok]
sec_tidx = pd.Series(sec_times).map(tidx).to_numpy()
print("labels", Y.shape, "coverage", float(np.isfinite(Y).mean()), flush=True)

np.save("/tmp/ds/X.npy", X); np.save("/tmp/ds/times.npy", np.array(times)); np.save("/tmp/ds/insts.npy", insts_arr)
np.save("/tmp/ds/Y.npy", Y); np.save("/tmp/ds/sec_times.npy", sec_times); np.save("/tmp/ds/sec_tidx.npy", sec_tidx)
import json; json.dump(FN, open("/tmp/ds/feats.json","w"))
print("saved, %.0fs" % (time.time()-t0), flush=True)
