"""逐个特征在验证区间上的 rank IC / IC_IR 读数。

IC 口径与训练共用 submission_main.section_rank_ic, 不再在脚本里重写。
读的是 artifacts/ds 下缓存好的张量。
"""

import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from submission_main import section_rank_ic  # noqa: E402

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
    P = np.asarray([X[int(st[t]), :, fi] for t in va])
    ic, ir = section_rank_ic(P, Y[va], sec_t[va])
    res[name] = (ic, ir)
for k, (ic, ir) in sorted(res.items(), key=lambda kv: -abs(kv[1][0]))[:15]:
    print("%-12s IC=%+.5f IR=%+.3f" % (k, ic, ir), flush=True)
