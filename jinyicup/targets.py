"""标签对齐与风格残差化。"""

import numpy as np
import pandas as pd


def make_targets(label, sections, instruments):
    """把 (date, instrument, vwap_return) 对成 [section, 股票]。"""
    insts = [str(x) for x in instruments]
    ipos = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    dates = pd.to_datetime(pd.Series(sections["date"]).reset_index(drop=True))
    sposi = pd.Series(np.arange(len(dates)), index=dates).groupby(level=0).first()
    Y = np.full((len(dates), len(insts)), np.nan, dtype=np.float32)
    la = label.copy()
    la["date"] = pd.to_datetime(la["date"])
    si = la["date"].map(sposi)
    ii = la["instrument"].astype(str).map(ipos)
    ok = (si.notna() & ii.notna() & la["vwap_return"].notna()).to_numpy()
    Y[si.to_numpy()[ok].astype(int), ii.to_numpy()[ok].astype(int)] = \
        la["vwap_return"].to_numpy()[ok].astype(np.float32)
    return Y


def section_style_matrix(X, sec_tidx, cfg):
    """每个截面在窗口末根 bar 上的代理风格矩阵 [S, 股票, len(resid_styles)]。"""
    styles = cfg.get("resid_styles")
    if not styles:
        return None
    fpos = [list(cfg["features"]).index(s) for s in styles]
    S = np.full((len(sec_tidx), X.shape[1], len(styles)), np.nan, dtype=np.float32)
    ok = np.isfinite(sec_tidx) & (sec_tidx >= 0)
    idx = sec_tidx[ok].astype(int)
    S[ok] = X[idx][:, :, fpos].astype(np.float32)
    return S


def style_residualize(y, style_mat, min_names=60):
    """逐截面把标签对代理风格做 OLS 残差化。"""
    y = np.asarray(y, dtype=np.float64)
    out = y.copy()
    for i in range(y.shape[0]):
        s = style_mat[i]
        ok = np.isfinite(y[i]) & np.all(np.isfinite(s), axis=1)
        if ok.sum() < min_names:
            continue
        Xs = np.column_stack([np.ones(int(ok.sum())), s[ok].astype(np.float64)])
        beta, *_ = np.linalg.lstsq(Xs, y[i][ok], rcond=None)
        out[i, ok] = y[i][ok] - Xs @ beta
    return out
