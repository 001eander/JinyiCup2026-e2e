"""特征一致性检查: 仓库实现 (e2e_model) vs 训练时缓存张量。

对同一个时间窗、同一批股票, 分别用两种方式算特征, 逐元素比较。
用法: python scripts/check_features.py --tensor_dir artifacts/ds --start 2022-01-04 --end 2022-01-14
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from e2e_model import FEATS  # noqa: E402
from e2e_pipeline import DEFAULTS, build_tensor, load_bars, section_frame  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--tensor_dir", default=os.path.join(REPO, "artifacts", "ds"))
p.add_argument("--start", default="2022-01-04 00:00:00")
p.add_argument("--end", default="2022-01-14 23:59:59")
p.add_argument("--buffer_days", type=int, default=20)
a = p.parse_args()

Xc = np.load(os.path.join(a.tensor_dir, "X.npy"), mmap_mode="r")
times_c = np.load(os.path.join(a.tensor_dir, "times.npy"))
insts_c = np.load(os.path.join(a.tensor_dir, "insts.npy"))
print("cached", Xc.shape, "times", len(times_c), "insts", len(insts_c), flush=True)

ds = dict(DEFAULTS)
insts = list(insts_c)
sec = section_frame(ds, a.start, a.end, insts)
buf = (pd.Timestamp(a.start) - pd.Timedelta(days=a.buffer_days)).strftime("%Y-%m-%d")
bars, src = load_bars(ds, buf, a.end, insts)
print("bars", len(bars), "source", src, flush=True)
X, sec2, _ = build_tensor(bars, sec, insts)
print("rebuilt", X.shape, flush=True)

tmap = pd.Series(np.arange(len(times_c)), index=pd.Index(times_c))
rows = tmap.reindex(np.array(sec2["date"].unique())).to_numpy()
ok = np.isfinite(rows)
rows = rows[ok].astype(int)
print("matched timestamps", len(rows), flush=True)

diffs = []
for i in rows:
    ts = times_c[i]
    j = np.searchsorted(np.array(sec2["date"].unique()), ts)
    blk_c = np.asarray(Xc[i], dtype=np.float32)
    blk_n = X[j].astype(np.float32)
    m = np.isfinite(blk_c).all(0) & np.isfinite(blk_n).all(0)
    if m.sum() == 0:
        continue
    diffs.append(np.nanmean(np.abs(blk_c[m] - blk_n[m])))
diffs = np.array(diffs)
print("meanAbsDiff over timestamps: mean=%.6f p50=%.6f p95=%.6f max=%.6f" % (
    diffs.mean(), np.percentile(diffs, 50), np.percentile(diffs, 95), diffs.max()), flush=True)

# 逐特征差异 (取第一个匹配时点)
blk_c = np.asarray(Xc[rows[0]], dtype=np.float32)
blk_n = X[0].astype(np.float32)
m = np.isfinite(blk_c).all(0) & np.isfinite(blk_n).all(0)
per = np.abs(blk_c[m] - blk_n[m]).mean(0)
order = np.argsort(-per)
print("worst features:", [(FEATS[k], round(float(per[k]), 6)) for k in order[:8]], flush=True)
