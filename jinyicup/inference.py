"""checkpoint 推理与比赛因子表输出。"""

import numpy as np
import pandas as pd
import torch

from .checkpoint import load_checkpoint
from .config import MODEL_PATH, TRAIN_CONFIG
from .datasources import section_frame
from .features import build_tensor
from .metrics import rank_average, smooth_scores


def predict_factor(datasources, start_date, end_date, checkpoint_path=MODEL_PATH,
                   config=None, log=print):
    """推理: 返回 ['date','instrument','factor'], 已与比赛股票池对齐。"""
    cfg = TRAIN_CONFIG if config is None else config
    models, _ = load_checkpoint(checkpoint_path, cfg)
    pool = section_frame(datasources, start_date, end_date, cfg=cfg)
    insts = sorted(pool["instrument"].unique().tolist())
    pool = section_frame(datasources, start_date, end_date, insts, cfg)
    sec = pool.drop_duplicates("date").reset_index(drop=True)
    X, _times, sec_tidx, MK = build_tensor(datasources, sec, insts, cfg, log=log)
    L = int(cfg["seq_len"])
    member_lens = [int(m.cfg["seq_len"]) for m in models]
    member_feats = [int(m.cfg["n_feat"]) for m in models]
    dates = pd.to_datetime(sec["date"])
    uniq = pd.Index(dates.unique())
    valid = np.isfinite(sec_tidx) & (sec_tidx >= L - 1)
    log(f"推理 sections={len(uniq)} valid={int(valid.sum())}")
    scores = np.full((len(uniq), len(insts)), np.nan, dtype=np.float64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models:
        m.to(dev).eval()
    for k in np.where(valid)[0]:
        t = int(sec_tidx[k])
        with torch.no_grad():
            preds = []
            for m, lm, nf in zip(models, member_lens, member_feats):
                x = np.ascontiguousarray(X[t - lm + 1:t + 1, :, :nf].transpose(1, 0, 2))
                xt = torch.from_numpy(x).to(dev).float()
                mk = np.ascontiguousarray(MK[t - lm + 1:t + 1])
                mt = torch.from_numpy(mk).to(dev).float()
                preds.append(m(xt, mt).cpu().numpy().reshape(1, -1))
        scores[k] = rank_average(preds)[0]

    smooth_w = float(cfg.get("smooth_w", 0.0))
    scores = smooth_scores(scores, smooth_w)

    pool_dates = pd.to_datetime(pool["date"])
    dmap = pd.Series(np.arange(len(uniq)), index=uniq)
    ii = pd.Series(np.arange(len(insts)), index=insts)
    d_row = dmap.reindex(pool_dates).to_numpy()
    i_row = ii.reindex(pool["instrument"]).to_numpy()
    keep = np.isfinite(d_row) & np.isfinite(i_row)
    d_ok = d_row[keep].astype(int)
    i_ok = i_row[keep].astype(int)
    vals = scores[d_ok, i_ok]
    good = np.isfinite(vals)
    out = pd.DataFrame({"date": pool_dates.to_numpy()[keep][good],
                        "instrument": pool["instrument"].to_numpy()[keep][good],
                        "factor": vals[good]})
    out = out.drop_duplicates(["date", "instrument"])
    log(f"因子输出 rows={len(out)} sections={out['date'].nunique()}")
    return out.sort_values(["date", "instrument"]).reset_index(drop=True)
