"""特征清单、特征计算与推理/训练共用张量构建。"""

import warnings

import dai
import numpy as np
import pandas as pd

from .bars import SNAPSHOT_COLS, _section_ends, load_bars
from .datasources import resolve_table

LEVELS = (1, 2, 3, 4, 5)

MARKET_FEATURES = ("ret1", "rday", "ret5d", "ret20d", "vol20d", "volr",
                   "sprddev", "pos20d", "skew20")

_INTRADAY_FEATURES = (
    "rv5", "dd5", "mom5", "conc5", "ofi5", "sprd5", "depth5", "trd5",
    "vwap5", "last5", "vrat5", "trend5", "first5", "range5",
)

_MICRO1M_FEATURES = (
    "m1ofi", "m1ofistd", "m1svr", "m1impact", "m1rskew", "m1upvr", "m1vend", "m1amtacc",
)


def feature_names():
    """可计算的全部特征名; 顺序固定, config 只从中挑选和排序。"""
    names = ["ret1", "r2", "r4", "r8", "rday", "gap", "hilo", "clv", "vwapdev", "vwappos"]
    for i in LEVELS:
        names += [f"bpx{i}", f"apx{i}", f"bvl{i}", f"avl{i}", f"bno{i}", f"ano{i}"]
    names += ["imb5", "oimb5", "imb5d", "oimb5d", "spread", "sprddev", "volr", "amtr",
              "volsr", "logvol", "logamt", "logtr", "avgtradesz", "depth", "cntdepth",
              "volsd", "relhigh", "rvol"]
    names += ["todpos", "isauction"]
    names += ["ret5d", "ret10d", "ret20d", "vol20d", "pos20d", "volr20",
              "amtr20", "hi20", "lo20", "skew20", "kurt20", "turn20"]
    names += list(_INTRADAY_FEATURES)
    names += list(_MICRO1M_FEATURES)
    return names


FEATURE_NAMES = feature_names()
BASE_FEATURE_NAMES = tuple(n for n in FEATURE_NAMES
                           if n not in _INTRADAY_FEATURES and n not in _MICRO1M_FEATURES)


def market_feature_names(features):
    """config 特征清单里能当市场状态用的那些, 顺序固定。"""
    chosen = set(features)
    return [n for n in MARKET_FEATURES if n in chosen]


def _prev_mean(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(2, w)).mean())


def _prev_std(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(3, w)).std())


def _prev_mean_series(instruments, series, w):
    tmp = pd.DataFrame({"instrument": np.asarray(instruments), "v": np.asarray(series, dtype=np.float64)})
    return tmp.groupby("instrument", sort=False)["v"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=min(2, w)).mean()).to_numpy()


def _compute_features(bars):
    """30 分钟 bar 表 -> 全部特征, 逐列落成 float32 以控制内存。"""
    b = bars[["date", "instrument"] + SNAPSHOT_COLS]
    b = b.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    g = b.groupby("instrument", sort=False)
    out = pd.DataFrame({"date": b["date"].to_numpy(), "instrument": b["instrument"].to_numpy()})

    def add(name, values):
        out[name] = np.asarray(values, dtype=np.float32)

    c = b["close"]
    bvol = b[[f"bid_volume{i}" for i in LEVELS]].sum(axis=1)
    avol = b[[f"ask_volume{i}" for i in LEVELS]].sum(axis=1)
    bnum = b[[f"bid_num_orders{i}" for i in LEVELS]].sum(axis=1)
    anum = b[[f"ask_num_orders{i}" for i in LEVELS]].sum(axis=1)
    allv = bvol + avol + 1e-9
    alln = bnum + anum + 1e-9
    add("ret1", c / g["close"].shift(1) - 1)
    add("r2", c / g["close"].shift(2) - 1)
    add("r4", c / g["close"].shift(4) - 1)
    add("r8", c / g["close"].shift(8) - 1)
    add("rday", c / b["pre_close"] - 1)
    add("gap", b["open"] / b["pre_close"] - 1)
    add("hilo", (b["high"] - b["low"]) / c)
    add("clv", (b["close"] - b["low"]) / (b["high"] - b["low"] + 1e-9))
    vw = b["amount"] / b["volume"].replace(0, np.nan)
    add("vwapdev", c / vw - 1)
    add("vwappos", (c - vw) / (b["high"] - b["low"] + 1e-9))
    for i in LEVELS:
        add(f"bpx{i}", b[f"bid_price{i}"] / c - 1)
        add(f"apx{i}", b[f"ask_price{i}"] / c - 1)
        add(f"bvl{i}", b[f"bid_volume{i}"] / allv)
        add(f"avl{i}", b[f"ask_volume{i}"] / allv)
        add(f"bno{i}", b[f"bid_num_orders{i}"] / alln)
        add(f"ano{i}", b[f"ask_num_orders{i}"] / alln)
    imb5 = (bvol - avol) / allv
    oimb5 = (bnum - anum) / alln
    add("imb5", imb5)
    add("oimb5", oimb5)
    add("imb5d", imb5.to_numpy() - _prev_mean_series(b["instrument"], imb5, 8))
    add("oimb5d", oimb5.to_numpy() - _prev_mean_series(b["instrument"], oimb5, 8))
    spread = (b["ask_price1"] - b["bid_price1"]) / c
    add("spread", spread)
    add("sprddev", spread.to_numpy() - _prev_mean_series(b["instrument"], spread, 8))
    add("volr", b["volume"] / (_prev_mean(g, "volume", 8) + 1e-9))
    add("amtr", b["amount"] / (_prev_mean(g, "amount", 8) + 1e-9))
    add("volsr", b["volume"] / (g["volume"].shift(1) + 1e-9))
    add("logvol", np.log1p(b["volume"]))
    add("logamt", np.log1p(b["amount"]))
    add("logtr", np.log1p(b["deal_number"]))
    add("avgtradesz", (b["amount"] / b["deal_number"].replace(0, np.nan))
        / (_prev_mean(g, "amount", 8) / _prev_mean(g, "deal_number", 8) + 1e-9))
    add("depth", allv / (_prev_mean(g, "volume", 8) + 1e-9))
    add("cntdepth", alln / (_prev_mean(g, "volume", 8) + 1e-9))
    add("volsd", _prev_std(g, "close", 8) / c)
    add("relhigh", c / (g["close"].transform(lambda s: s.shift(1).rolling(8, min_periods=2).max()) + 1e-9))
    add("rvol", b["volume"] / (_prev_mean(g, "volume", 8) ** 2 + 1e-9))
    tod = b["date"].dt.hour * 60 + b["date"].dt.minute
    add("todpos", ((tod - 565) / (900 - 565)).clip(0, 1))
    add("isauction", (tod == 565).astype(np.float32))

    pct = g["close"].pct_change()
    add("ret5d", c / g["close"].shift(40) - 1)
    add("ret10d", c / g["close"].shift(80) - 1)
    add("ret20d", c / g["close"].shift(160) - 1)
    add("vol20d", pct.transform(lambda s: s.rolling(160, min_periods=20).std()))
    lo20 = g["low"].transform(lambda s: s.rolling(160, min_periods=20).min())
    hi20 = g["high"].transform(lambda s: s.rolling(160, min_periods=20).max())
    add("pos20d", (c - lo20) / (hi20 - lo20 + 1e-9))
    add("volr20", b["volume"] / (g["volume"].transform(
        lambda s: s.rolling(160, min_periods=20).mean()) + 1e-9))
    add("amtr20", b["amount"] / (g["amount"].transform(
        lambda s: s.rolling(160, min_periods=20).mean()) + 1e-9))
    add("hi20", c / (hi20 + 1e-9) - 1)
    add("lo20", c / (lo20 + 1e-9) - 1)
    add("skew20", pct.transform(lambda s: s.rolling(160, min_periods=40).skew()))
    add("kurt20", pct.transform(lambda s: s.rolling(160, min_periods=40).kurt()))
    add("turn20", g["volume"].transform(lambda s: s.rolling(20, min_periods=4).mean())
        / (g["volume"].transform(lambda s: s.rolling(160, min_periods=20).mean()) + 1e-9))
    return out[["date", "instrument"] + list(BASE_FEATURE_NAMES)]


def build_features(bars, features):
    """唯一的特征实现: 返回 date, instrument 加请求的特征 (float32)。"""
    names = list(features)
    unknown = [n for n in names if n not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"未知特征 {', '.join(unknown)}; 可选特征共 {len(FEATURE_NAMES)} 个")
    out = _compute_features(bars)
    for name in names:
        if name not in out.columns:
            out[name] = np.float32(np.nan)
    return out[["date", "instrument"] + names]


_INTRADAY_COLS = (
    ["date", "instrument", "open", "high", "low", "close", "volume", "amount", "deal_number"]
    + ["ask_price1", "bid_price1"]
    + [f"bid_volume{i}" for i in LEVELS] + [f"ask_volume{i}" for i in LEVELS]
)


def _intraday_features(raw, times):
    """5 分钟 bar 聚合成每个 30 分钟 bar 的日内路径特征。"""
    if raw is None or len(raw) == 0:
        return None
    keep = [c for c in _INTRADAY_COLS if c in raw.columns]
    raw = raw.loc[:, keep].copy()
    raw = raw.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    stamps = raw["date"].to_numpy().astype("datetime64[ns]")
    t = np.asarray(times, dtype="datetime64[ns]")
    idx = np.searchsorted(t, stamps, side="left")
    ok = idx < len(t)
    mapped = np.full(len(raw), np.datetime64("NaT"), dtype="datetime64[ns]")
    mapped[ok] = t[idx[ok]]
    gap = mapped - stamps
    ok = ok & (gap >= np.timedelta64(0, "m")) & (gap <= np.timedelta64(30, "m"))
    if not ok.any():
        return None
    raw = raw.loc[ok].copy()
    raw["date"] = mapped[ok]
    raw["instrument"] = raw["instrument"].astype(str)

    bidv = raw[[f"bid_volume{i}" for i in LEVELS]].sum(axis=1)
    askv = raw[[f"ask_volume{i}" for i in LEVELS]].sum(axis=1)
    allv = bidv + askv + 1e-9
    raw["ofi"] = (bidv - askv) / allv
    raw["sprd"] = (raw["ask_price1"] - raw["bid_price1"]) / raw["close"].replace(0, np.nan)
    raw["depth"] = allv / raw["volume"].replace(0, np.nan)
    raw["ret_all"] = raw.groupby("instrument", sort=False)["close"].pct_change()
    first_close = raw.groupby(["date", "instrument"], sort=False)["close"].transform("first")
    raw["cum"] = raw["close"] / first_close.replace(0, np.nan)
    raw["peak"] = raw.groupby(["date", "instrument"], sort=False)["cum"].cummax()
    raw["dd"] = raw["cum"] / raw["peak"].replace(0, np.nan) - 1.0

    g = raw.groupby(["date", "instrument"], sort=False, observed=True)
    out = pd.DataFrame({
        "rv5": g["ret_all"].std(),
        "dd5": g["dd"].min(),
        "mom5": g["close"].last() / g["open"].first().replace(0, np.nan) - 1.0,
        "conc5": g["volume"].max() / g["volume"].sum().replace(0, np.nan),
        "ofi5": g["ofi"].mean(),
        "sprd5": g["sprd"].mean(),
        "depth5": g["depth"].mean(),
        "trd5": g["deal_number"].mean(),
        "vwap5": g["amount"].sum() / g["volume"].sum().replace(0, np.nan)
                 / g["close"].last().replace(0, np.nan) - 1.0,
        "last5": g["ret_all"].last(),
        "vrat5": g["volume"].last() / g["volume"].mean().replace(0, np.nan),
        "trend5": (g["close"].last() - g["open"].first())
                  / (g["high"].max() - g["low"].min() + 1e-9),
        "first5": g["ret_all"].first(),
        "range5": (g["high"].max() - g["low"].min())
                  / g["close"].last().replace(0, np.nan),
    }).reset_index()
    out["instrument"] = out["instrument"].astype(str)
    return out[["date", "instrument"] + list(_INTRADAY_FEATURES)]


_MICRO1M_COLS = (
    ["date", "instrument", "close", "volume", "amount"]
    + [f"bid_volume{i}" for i in LEVELS] + [f"ask_volume{i}" for i in LEVELS]
)


def _micro1m_features(raw, times):
    """1 分钟 bar 聚合成每个 30 分钟 bar 的微观结构特征。"""
    if raw is None or len(raw) == 0:
        return None
    keep = [c for c in _MICRO1M_COLS if c in raw.columns]
    raw = raw.loc[:, keep].copy()
    raw = raw.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    stamps = raw["date"].to_numpy().astype("datetime64[ns]")
    t = np.asarray(times, dtype="datetime64[ns]")
    idx = np.searchsorted(t, stamps, side="left")
    ok = idx < len(t)
    mapped = np.full(len(raw), np.datetime64("NaT"), dtype="datetime64[ns]")
    mapped[ok] = t[idx[ok]]
    gap = mapped - stamps
    ok = ok & (gap >= np.timedelta64(0, "m")) & (gap <= np.timedelta64(30, "m"))
    if not ok.any():
        return None
    raw = raw.loc[ok].copy()
    raw["date"] = mapped[ok]
    raw["instrument"] = raw["instrument"].astype(str)

    bidv = raw[[f"bid_volume{i}" for i in LEVELS]].sum(axis=1)
    askv = raw[[f"ask_volume{i}" for i in LEVELS]].sum(axis=1)
    raw["ofi"] = (bidv - askv) / (bidv + askv + 1e-9)
    raw["ret"] = raw.groupby("instrument", sort=False)["close"].pct_change()
    raw["svol"] = np.sign(raw["ret"].fillna(0.0)) * raw["volume"]
    raw["imp"] = raw["ret"].abs() / (np.sqrt(raw["amount"]) + 1e-9)
    raw["upvol"] = raw["volume"].where(raw["ret"] > 0, 0.0)
    raw["min_idx"] = raw.groupby(["date", "instrument"], sort=False).cumcount()

    g = raw.groupby(["date", "instrument"], sort=False, observed=True)
    vol_sum = g["volume"].sum().replace(0, np.nan)
    out = pd.DataFrame({
        "m1ofi": g["ofi"].mean(),
        "m1ofistd": g["ofi"].std(),
        "m1svr": g["svol"].sum() / vol_sum,
        "m1impact": g["imp"].mean(),
        "m1rskew": g["ret"].skew(),
        "m1upvr": g["upvol"].sum() / vol_sum,
        "m1vend": g.apply(lambda d: d.loc[d["min_idx"] >= d["min_idx"].max() - 4, "volume"].sum(),
                          include_groups=False) / vol_sum,
        "m1amtacc": g.apply(lambda d: (d["min_idx"] * d["volume"]).sum(),
                            include_groups=False) / vol_sum / g["min_idx"].max().replace(0, np.nan),
    }).reset_index()
    out["instrument"] = out["instrument"].astype(str)
    return out[["date", "instrument"] + list(_MICRO1M_FEATURES)]


def load_micro1m_features(datasources, start, end, instruments, times):
    """按月读取 1 分钟 bar 并聚合成 30 分钟微观结构特征。"""
    table = resolve_table(datasources, "bar1m")
    if not table:
        return None
    insts = [str(x) for x in instruments]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    cursor = start_ts.normalize().replace(day=1)
    frames = []
    while cursor <= end_ts:
        nxt = cursor + pd.offsets.MonthBegin(1)
        chunk_end = min(nxt - pd.Timedelta(seconds=1), end_ts)
        try:
            raw = dai.query(
                f"SELECT {', '.join(_MICRO1M_COLS)} FROM {table}",
                filters={"date": [cursor.strftime("%Y-%m-%d %H:%M:%S"),
                                  chunk_end.strftime("%Y-%m-%d %H:%M:%S")],
                         "instrument": insts}).df()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 1 分钟表 {table} 查询失败({exc!r}), 跳过微观结构特征", flush=True)
            return None
        if len(raw):
            part = _micro1m_features(raw, times)
            if part is not None:
                frames.append(part)
        cursor = nxt
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def load_intraday_features(datasources, start, end, instruments, times):
    """按月读取 5 分钟 bar 并聚合成 30 分钟日内特征。"""
    table = resolve_table(datasources, "bar5m")
    if not table:
        return None
    insts = [str(x) for x in instruments]
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    cursor = start_ts.normalize().replace(day=1)
    frames = []
    while cursor <= end_ts:
        nxt = cursor + pd.offsets.MonthBegin(1)
        chunk_end = min(nxt - pd.Timedelta(seconds=1), end_ts)
        try:
            raw = dai.query(
                f"SELECT {', '.join(_INTRADAY_COLS)} FROM {table}",
                filters={"date": [cursor.strftime("%Y-%m-%d %H:%M:%S"),
                                  chunk_end.strftime("%Y-%m-%d %H:%M:%S")],
                         "instrument": insts}).df()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 5 分钟表 {table} 查询失败({exc!r}), 跳过日内特征", flush=True)
            return None
        if len(raw):
            part = _intraday_features(raw, times)
            if part is not None:
                frames.append(part)
        cursor = nxt
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _normalize_block(block):
    """按 bar 时点做横截面标准化, 只处理给定的行。"""
    if block.dtype != np.float32:
        tmp = block.astype(np.float32)
        _normalize_block(tmp)
        block[...] = tmp
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(block, axis=1, keepdims=True)
        sd = np.nanstd(block, axis=1, keepdims=True)
        block -= mu
        block /= (sd + 1e-6)
    np.nan_to_num(block, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _ns(ts):
    return pd.Timestamp(ts).to_datetime64().astype("datetime64[ns]")


def _bar_source(datasources, start, end, cfg, log):
    """选定 bar 源, 并用一次 DISTINCT 查询得到全部 bar 时点。"""
    keys = cfg["datasources"]
    t30 = resolve_table(datasources, keys["bar30m"])
    if t30:
        try:
            frame = dai.query(f"SELECT DISTINCT date FROM {t30}",
                              filters={"date": [start, end]}).df()
        except Exception as exc:  # noqa: BLE001
            log(f"[warn] 30 分钟表 {t30} 不可用({exc!r}), 改用 1 分钟聚合")
        else:
            stamps = pd.DatetimeIndex(pd.to_datetime(frame["date"])) if len(frame) else []
            if len(stamps):
                return "30m", np.sort(stamps.unique().to_numpy().astype("datetime64[ns]"))
            log(f"[warn] 30 分钟表 {t30} 在区间内为空, 改用 1 分钟聚合")
    t1 = resolve_table(datasources, keys["bar1m"], required=True)
    try:
        frame = dai.query(f"SELECT DISTINCT date FROM {t1}",
                          filters={"date": [start, end]}).df()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"查询 1 分钟表 {t1} 失败: {exc!r}") from exc
    ends = _section_ends(frame["date"], cfg["section_times"]) if len(frame) else \
        np.array([], dtype="datetime64[ns]")
    return "1m", ends


def build_tensor(datasources, sections, instruments, cfg, log=print):
    """特征张量 [bar 时点, 股票, 特征] 与截面到时间轴的映射。"""
    feats = list(cfg["features"])
    mfeats = market_feature_names(feats)
    buffer_days = int(cfg["buffer_days"])
    insts = [str(x) for x in instruments]
    sec_dates = pd.to_datetime(pd.Series(sections["date"]).reset_index(drop=True))
    query_start = sec_dates.min() - pd.Timedelta(days=buffer_days)
    query_end = sec_dates.max()
    source, times = _bar_source(datasources,
                                query_start.strftime("%Y-%m-%d %H:%M:%S"),
                                query_end.strftime("%Y-%m-%d %H:%M:%S"), cfg, log)
    log(f"bar 源 {source} times {len(times)} instruments {len(insts)} "
        f"区间 {query_start}~{query_end}")
    x_dtype = np.float16 if cfg.get("tensor_fp16") else np.float32
    X = np.full((len(times), len(insts), len(feats)), np.nan, dtype=x_dtype)
    M = np.full((len(times), len(mfeats)), np.nan, dtype=np.float32)
    tpos = pd.Series(np.arange(len(times)), index=pd.Index(times))
    ipos = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    used_sources = []
    for year in range(query_start.year, query_end.year + 1):
        core_start = max(query_start, pd.Timestamp(year=year, month=1, day=1))
        core_end = min(query_end, pd.Timestamp(year=year, month=12, day=31,
                                               hour=23, minute=59, second=59))
        if core_end < core_start:
            continue
        load_start = max(core_start - pd.Timedelta(days=buffer_days),
                         pd.Timestamp(cfg["train_start"]))
        if load_start > core_end:
            continue
        bars, source = load_bars(datasources,
                                 load_start.strftime("%Y-%m-%d %H:%M:%S"),
                                 core_end.strftime("%Y-%m-%d %H:%M:%S"), insts, cfg)
        if source not in used_sources:
            used_sources.append(source)
        feat = build_features(bars, feats)
        del bars
        if any(n in _INTRADAY_FEATURES for n in feats):
            intra = load_intraday_features(datasources, load_start, core_end, insts, times)
            if intra is not None:
                drop = [n for n in _INTRADAY_FEATURES if n in feat.columns]
                feat = feat.drop(columns=drop)
                feat = feat.merge(intra, on=["date", "instrument"], how="left")
        if any(n in _MICRO1M_FEATURES for n in feats):
            micro = load_micro1m_features(datasources, load_start, core_end, insts, times)
            if micro is not None:
                drop = [n for n in _MICRO1M_FEATURES if n in feat.columns]
                feat = feat.drop(columns=drop)
                feat = feat.merge(micro, on=["date", "instrument"], how="left")
        for name in feats:
            if name not in feat.columns:
                feat[name] = np.float32(np.nan)
        inside = (feat["date"] >= core_start) & (feat["date"] <= core_end)
        feat = feat.loc[inside]
        rows = feat["date"].map(tpos)
        cols = feat["instrument"].map(ipos)
        ok = rows.notna().to_numpy() & cols.notna().to_numpy()
        r = rows.to_numpy()[ok].astype(int)
        c = cols.to_numpy()[ok].astype(int)
        vals = feat[feats].to_numpy(dtype=np.float32)
        if len(r):
            X[r, c, :] = vals[ok]
        if mfeats:
            mkt = feat.groupby("date", sort=False)[mfeats].mean()
            stamps = np.asarray(mkt.index, dtype="datetime64[ns]")
            mrow = np.searchsorted(times, stamps)
            if mrow.max(initial=-1) >= len(times) or not np.array_equal(times[mrow], stamps):
                raise ValueError("市场状态向量的 bar 时点不在 bar 源里")
            M[mrow] = mkt.to_numpy(dtype=np.float32)
            del mkt
        del feat, vals
        lo = int(np.searchsorted(times, _ns(core_start), side="left"))
        hi = int(np.searchsorted(times, _ns(core_end), side="right"))
        if hi > lo:
            _normalize_block(X[lo:hi])
        log(f"{year} bars {len(r)} tensor 行 {lo}:{hi}")
    log(f"load_bars 实际源 {','.join(used_sources) or '<无>'}")
    sec_tidx = np.searchsorted(times, sec_dates.to_numpy().astype("datetime64[ns]"),
                               side="right") - 1
    return X, times, sec_tidx, M
