"""提交入口。

三条约束 (对应 docs/adr/):

- 平台加载随包提交的 checkpoint 后只做推理, 从不重训 (ADR-0005)。
- 因子列名是 `factor`, 不是规则页写的 `score` (ADR-0004)。
- 包内 `datasources` 是唯一的行情数据来源, 不回退到任何写死的行情表 (ADR-0002)。
"""

import json
import re
import sys
import warnings

import dai
import numpy as np
import pandas as pd
import torch
from torch import nn

# ==== 2. 数据源解析 ====

# 股票池是元数据, 平台没注入时只回退到这一张表; 这是全文件唯一写死的表名。
POOL_TABLE = "cpt_jyc_2026_instruments"

# 每个逻辑数据源可接受的键名/表名片段 (统一转成小写字母数字后做匹配)
_SOURCE_ALIASES = {
    "bar1m": ("bar1m", "1m"),
    "bar5m": ("bar5m", "5m"),
    "bar15m": ("bar15m", "15m"),
    "bar30m": ("bar30m", "30m"),
    "instruments": ("instruments", "instrument", "universe", "pool"),
    "vwap": ("vwap", "label"),
    "pool": ("instruments", "instrument", "universe", "pool"),
}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _iter_sources(datasources):
    """把平台注入的 datasources 展开成 [(键, 表名), ...]。

    支持 dict-like、表名列表/元组/集合、带 `name` 的对象, 以及值本身是
    `{"name"/"table"/"id": ...}` 的嵌套映射。
    """
    if datasources is None:
        return []
    if hasattr(datasources, "items"):
        items = list(datasources.items())
    elif isinstance(datasources, (list, tuple, set, frozenset)):
        items = [(None, v) for v in datasources]
    elif hasattr(datasources, "_asdict"):
        items = list(datasources._asdict().items())
    elif hasattr(datasources, "__dict__") and not isinstance(datasources, (str, bytes)):
        items = [(k, v) for k, v in vars(datasources).items() if not k.startswith("_")]
    else:
        items = [(None, datasources)]

    out = []
    for k, v in items:
        name = v
        if hasattr(v, "items") and not isinstance(v, (str, bytes)):
            name = v.get("table") or v.get("name") or v.get("id") if hasattr(v, "get") else None
        elif not isinstance(v, (str, bytes)) and hasattr(v, "name"):
            name = v.name
        if name is None:
            continue
        name = str(name).strip()
        if name:
            out.append(("" if k is None else str(k), name))
    return out


def _alias_hit(alias, text):
    """alias 是否出现在 text 里; 数字开头的 alias 不能紧跟在前一位数字后面。

    这样 `bar15m` 永远不会匹配 `5m`, 但 `bar15m` 自己仍由 `15m` 命中。
    """
    if not alias or not text:
        return False
    start = 0
    while True:
        i = text.find(alias, start)
        if i < 0:
            return False
        if not (alias[0].isdigit() and i > 0 and text[i - 1].isdigit()):
            return True
        start = i + 1


def resolve_table(datasources, key, required=False):
    """从注入的 datasources 里解析逻辑数据源对应的物理表名。

    先按键名精确匹配语义键, 再按键名/表名里的别名片段匹配。找不到时返回 None;
    required=True 则抛 KeyError 并列出平台注入的内容, 绝不回退到任何行情表。
    """
    items = _iter_sources(datasources)
    want = _norm(key)
    for k, v in items:
        if _norm(k) == want:
            return v
    for alias in _SOURCE_ALIASES.get(key, (key,)):
        a = _norm(alias)
        for k, v in items:
            if _alias_hit(a, _norm(k)) or _alias_hit(a, _norm(v)):
                return v
    if required:
        keys = ", ".join(f"{k}={v}" for k, v in items) or "<空>"
        raise KeyError(f"datasources 缺少 {key} 表 (平台注入: {keys}); "
                       f"不会回退到任何写死的行情表")
    return None


def section_frame(datasources, start, end, instruments=None):
    """比赛的截面时点表 (date, instrument), 按日期和股票排序去重。"""
    table = resolve_table(datasources, "instruments") or POOL_TABLE
    filters = {"date": [start, end]}
    if instruments is not None:
        filters["instrument"] = list(instruments)
    sec = dai.query(f"SELECT date, instrument FROM {table}", filters=filters).df()
    sec["date"] = pd.to_datetime(sec["date"])
    return (sec.drop_duplicates(["date", "instrument"])
               .sort_values(["date", "instrument"])
               .reset_index(drop=True))


# ==== 3. bar 加载 ====

SECTION_TIMES = ("09:30", "10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30")

SNAPSHOT_COLS = [
    "pre_close", "open", "high", "low", "close", "deal_number", "volume", "amount",
    "ask_price1", "ask_price2", "ask_price3", "ask_price4", "ask_price5",
    "bid_price1", "bid_price2", "bid_price3", "bid_price4", "bid_price5",
    "ask_volume1", "ask_volume2", "ask_volume3", "ask_volume4", "ask_volume5",
    "bid_volume1", "bid_volume2", "bid_volume3", "bid_volume4", "bid_volume5",
    "ask_num_orders1", "ask_num_orders2", "ask_num_orders3", "ask_num_orders4", "ask_num_orders5",
    "bid_num_orders1", "bid_num_orders2", "bid_num_orders3", "bid_num_orders4", "bid_num_orders5",
]


def _section_offsets():
    """截面时刻相对当日零点的纳秒偏移。"""
    return np.array([(int(t[:2]) * 3600 + int(t[3:6]) * 60) * 1_000_000_000
                     for t in SECTION_TIMES], dtype="int64")


def _day_ns(stamps):
    """时间序列的当日零点 (纳秒整数), 与 pandas 的 datetime 精度无关。"""
    return (pd.DatetimeIndex(stamps).normalize()
            .to_numpy().astype("datetime64[ns]").astype("int64"))


def _section_ends(stamps):
    """把分钟时间戳映射到当天不小于它的最早截面时刻, 超过 14:30 的丢弃。"""
    stamps = pd.DatetimeIndex(pd.to_datetime(stamps))
    if len(stamps) == 0:
        return np.array([], dtype="datetime64[ns]")
    offs = _section_offsets()
    day = _day_ns(stamps)
    tod = stamps.to_numpy().astype("datetime64[ns]").astype("int64") - day
    idx = np.searchsorted(offs, tod, side="left")
    ok = idx < len(offs)
    ends = day[ok] + offs[idx[ok]]
    return np.unique(ends.astype("datetime64[ns]"))


def _require_full_schema(frame, table):
    missing = [c for c in ["instrument"] + SNAPSHOT_COLS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"表 {table} 不是全字段 bar 表, 缺少 {', '.join(missing)}; "
            f"只接受 date, instrument 加 {len(SNAPSHOT_COLS)} 个快照列的全字段结构")


def _query_bar_rows(table, start, end, instruments):
    cols = ",".join(["date", "instrument"] + SNAPSHOT_COLS)
    filters = {"date": [start, end]}
    if instruments is not None and len(instruments):
        filters["instrument"] = list(instruments)
    try:
        frame = dai.query(f"SELECT {cols} FROM {table}", filters=filters).df()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"查询 bar 表 {table} 失败: {exc!r}") from exc
    _require_full_schema(frame, table)
    if len(frame):
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame["instrument"] = frame["instrument"].astype(str)
    return frame


def _fill_pre_close(bars):
    """窗口内没有 pre_close 时用上一交易日收盘乘复权因子补齐, 再退回 open。"""
    b = bars.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    day = b["date"].dt.normalize()
    g = b.groupby("instrument", sort=False)
    first = b.groupby(["instrument", day], sort=False).head(1).index
    pre = pd.Series(np.nan, index=b.index, dtype="float64")
    pre.loc[first] = g["close"].shift(1).loc[first].to_numpy()
    if "adjust_factor" in b.columns:
        ratio = pd.Series(1.0, index=b.index, dtype="float64")
        ratio.loc[first] = (b.loc[first, "adjust_factor"].to_numpy()
                            / g["adjust_factor"].shift(1).loc[first].to_numpy())
        pre = pre * ratio
    pre = pre.groupby([b["instrument"], day], sort=False).transform("ffill")
    b["pre_close"] = b["pre_close"].fillna(pre).fillna(b["open"])
    return b


def _empty_bars():
    return pd.DataFrame(columns=["date", "instrument"] + SNAPSHOT_COLS)


def _aggregate_1m(raw):
    """把 1 分钟 bar 按截面结束时刻聚合 (窗口 (t-30min, t])。"""
    if len(raw) == 0:
        return _empty_bars()
    b = raw.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    offs = _section_offsets()
    day = _day_ns(b["date"])
    tod = b["date"].to_numpy().astype("datetime64[ns]").astype("int64") - day
    idx = np.searchsorted(offs, tod, side="left")
    keep = idx < len(offs)
    if not keep.any():
        return _empty_bars()
    b = b.loc[keep].copy()
    b["date"] = (day[keep] + offs[idx[keep]]).astype("datetime64[ns]")
    b = b.sort_values(["instrument", "date"], kind="mergesort")
    g = b.groupby(["instrument", "date"], sort=False)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "amount": g["amount"].sum(),
        "deal_number": g["deal_number"].sum(),
    })
    for c in SNAPSHOT_COLS:
        if c not in out.columns:
            out[c] = g[c].last()
    return out.reset_index()[["date", "instrument"] + SNAPSHOT_COLS]


def load_bars(datasources, start, end, instruments):
    """返回 (bars, source)。优先注入的 30 分钟表; 为空或未注入时由 1 分钟表聚合。

    只接受全字段结构: 查询失败或缺少 instrument / 任一快照列都立刻抛 ValueError,
    并在消息里带上物理表名。没有 28 列适配, 也没有模块级 schema 缓存。
    """
    t30 = resolve_table(datasources, "bar30m")
    if t30:
        bars = _query_bar_rows(t30, start, end, instruments)
        if len(bars):
            return bars[["date", "instrument"] + SNAPSHOT_COLS], "30m"
        print(f"[warn] 30 分钟表 {t30} 在区间内为空, 改用 1 分钟聚合", flush=True)
    t1 = resolve_table(datasources, "bar1m", required=True)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    pieces, cursor = [], lo.normalize()
    while cursor <= hi:
        chunk_end = min(cursor + pd.DateOffset(months=1) - pd.Timedelta(seconds=1), hi)
        raw = _query_bar_rows(t1,
                              (cursor - pd.Timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S"),
                              chunk_end.strftime("%Y-%m-%d %H:%M:%S"), instruments)
        if len(raw):
            piece = _aggregate_1m(raw)
            if len(piece):
                pieces.append(piece)
        cursor = chunk_end + pd.Timedelta(seconds=1)
    if not pieces:
        return _empty_bars(), "1m"
    bars = pd.concat(pieces, ignore_index=True).drop_duplicates(["instrument", "date"])
    bars = _fill_pre_close(bars)
    bars = bars[(bars["date"] >= lo) & (bars["date"] <= hi)]
    return bars.reset_index(drop=True), "1m"


# ==== 4. 特征 ====

LEVELS = (1, 2, 3, 4, 5)


def feature_names():
    names = ["ret1", "r2", "r4", "r8", "rday", "gap", "hilo", "clv", "vwapdev", "vwappos"]
    for i in LEVELS:
        names += [f"bpx{i}", f"apx{i}", f"bvl{i}", f"avl{i}", f"bno{i}", f"ano{i}"]
    names += ["imb5", "oimb5", "imb5d", "oimb5d", "spread", "sprddev", "volr", "amtr",
              "volsr", "logvol", "logamt", "logtr", "avgtradesz", "depth", "cntdepth",
              "volsd", "relhigh", "rvol"]
    return names


FEATS = feature_names()


def _prev_mean(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(2, w)).mean())


def _prev_std(g, col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=min(3, w)).std())


def _prev_mean_series(instruments, series, w):
    """对尚未并入表的 Series 计算按票的上一窗口滚动均值。"""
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
    return out[["date", "instrument"] + FEATS]


def build_features(bars, features=None):
    """唯一的特征实现: 返回 date, instrument 加请求的特征 (float32)。"""
    names = list(FEATS if features is None else features)
    unknown = [n for n in names if n not in FEATS]
    if unknown:
        raise ValueError(f"未知特征 {', '.join(unknown)}; 可选特征共 {len(FEATS)} 个 (见 FEATS)")
    out = _compute_features(bars)
    return out[["date", "instrument"] + names]


def _normalize_block(block):
    """按 bar 时点做横截面标准化, 只处理给定的行。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(block, axis=1, keepdims=True)
        sd = np.nanstd(block, axis=1, keepdims=True)
        block -= mu
        block /= (sd + 1e-6)
    np.nan_to_num(block, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _ns(ts):
    """Timestamp -> datetime64[ns], 不受 pandas 内部精度影响。"""
    return pd.Timestamp(ts).to_datetime64().astype("datetime64[ns]")


def _bar_source(datasources, start, end, log):
    """选定 bar 源, 并用一次 DISTINCT 查询得到全部 bar 时点。"""
    t30 = resolve_table(datasources, "bar30m")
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
    t1 = resolve_table(datasources, "bar1m", required=True)
    try:
        frame = dai.query(f"SELECT DISTINCT date FROM {t1}",
                          filters={"date": [start, end]}).df()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"查询 1 分钟表 {t1} 失败: {exc!r}") from exc
    return "1m", _section_ends(frame["date"]) if len(frame) else np.array([], dtype="datetime64[ns]")


def build_tensor(datasources, sections, instruments, cfg, log=print):
    """特征张量 [bar 时点, 股票, 特征] 与截面到时间轴的映射。

    按日历年分块加载 (每块带 buffer_days 回看), 写入一次性分配的内存张量,
    只对当年写入的行做横截面标准化。不使用 memmap, 也不留模块级状态。
    """
    feats = list(cfg.get("features") or FEATS)
    buffer_days = int(cfg.get("buffer_days", 20))
    insts = [str(x) for x in instruments]
    sec_dates = pd.to_datetime(pd.Series(sections["date"]).reset_index(drop=True))
    query_start = sec_dates.min() - pd.Timedelta(days=buffer_days)
    query_end = sec_dates.max()
    source, times = _bar_source(datasources,
                                query_start.strftime("%Y-%m-%d %H:%M:%S"),
                                query_end.strftime("%Y-%m-%d %H:%M:%S"), log)
    log(f"bar 源 {source} times {len(times)} instruments {len(insts)} "
        f"区间 {query_start}~{query_end}")
    X = np.full((len(times), len(insts), len(feats)), np.nan, dtype=np.float32)
    tpos = pd.Series(np.arange(len(times)), index=pd.Index(times))
    ipos = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    for year in range(query_start.year, query_end.year + 1):
        core_start = max(query_start, pd.Timestamp(year=year, month=1, day=1))
        core_end = min(query_end, pd.Timestamp(year=year, month=12, day=31,
                                               hour=23, minute=59, second=59))
        if core_end < core_start:
            continue
        load_start = core_start - pd.Timedelta(days=buffer_days)
        bars, _ = load_bars(datasources,
                            load_start.strftime("%Y-%m-%d %H:%M:%S"),
                            core_end.strftime("%Y-%m-%d %H:%M:%S"), insts)
        feat = build_features(bars, feats)
        del bars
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
        del feat, vals
        lo = int(np.searchsorted(times, _ns(core_start), side="left"))
        hi = int(np.searchsorted(times, _ns(core_end), side="right"))
        if hi > lo:
            _normalize_block(X[lo:hi])
        log(f"{year} bars {len(r)} tensor 行 {lo}:{hi}")
    sec_tidx = np.searchsorted(times, sec_dates.to_numpy().astype("datetime64[ns]"),
                               side="right") - 1
    return X, times, sec_tidx


def make_targets(label, sections, instruments):
    """把 (date, instrument, vwap_return) 对成 [section, 股票]。

    `sections` 每行是一个截面; 同一日期出现多次时只填第一行。调用方通常先按
    日期去重, 避免重复的截面行。
    """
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


def peak_rss_gib():
    """进程峰值 RSS (GiB); Linux 以外无法取到同一口径时返回 nan。"""
    try:
        import resource
    except ImportError:
        return float("nan")
    if not sys.platform.startswith("linux"):
        return float("nan")
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 ** 2)


# ==== 5. 模型 ====

# ticket 7 会把下面这些默认值搬进 config.json; 在此之前先保持原样。
SEQ_LEN = 8


class SeqModel(nn.Module):
    def __init__(self, n_feat=len(FEATS), seq_len=SEQ_LEN, d_model=64,
                 nhead=4, nlayers=2, dropout=0.2):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, seq_len=seq_len, d_model=d_model,
                        nhead=nhead, nlayers=nlayers, dropout=dropout)
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        shp = x.shape
        if x.dim() == 4:
            x = x.reshape(-1, shp[-2], shp[-1])
        h = self.enc(self.proj(x) + self.pos).mean(dim=1)
        out = self.head(h).squeeze(-1)
        if len(shp) == 4:
            out = out.view(shp[0], shp[1])
        return out


# ==== 6. checkpoint 读写 ====

# ticket 7 会在这里加 config 快照和 config_hash 校验; 本 ticket 保持现有 payload。


def save_weights(models, path, extra=None):
    """把集成里每个模型的 state_dict 存成 JSON 文本。"""
    payload = {"models": [], "feats": FEATS, "seq_len": SEQ_LEN,
               "section_times": list(SECTION_TIMES), "extra": extra or {}}
    for m in models:
        sd = {}
        for k, v in m.state_dict().items():
            t = v.detach().cpu()
            sd[k] = {"dtype": str(t.dtype).replace("torch.", ""),
                     "shape": list(t.shape),
                     "data": np.round(t.reshape(-1).numpy(), 6).tolist()}
        payload["models"].append({"cfg": m.cfg, "state_dict": sd})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return path


def load_weights(path, map_location="cpu"):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    models = []
    for item in payload["models"]:
        m = SeqModel(**item["cfg"])
        sd = {}
        for k, meta in item["state_dict"].items():
            t = torch.tensor(meta["data"], dtype=getattr(torch, meta["dtype"]))
            sd[k] = t.reshape(meta["shape"]).to(map_location)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, payload


# ==== 7. 指标 ====
# 训练和推理共用这一份实现; 段号按设计文档固定, 避免后面整体重排。


def _section_matrix(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是 [section, 股票] 的二维数组, 收到形状 {arr.shape}")
    return arr


def _pct_ranks(values):
    """横截面百分位 rank, 平移到 [-0.5, 0.5]。"""
    return pd.Series(np.asarray(values, dtype=np.float64)).rank(pct=True).to_numpy() - 0.5


def cross_section_ranks(target, min_names=50):
    """逐 section 的横截面百分位 rank, float32 [S, N]。

    每行只在有限值上排序并平移到 [-0.5, 0.5]; 有限值少于 `min_names` 的行
    整行保持 NaN, 无效位置也保持 NaN。
    """
    t = _section_matrix(target, "target")
    out = np.full(t.shape, np.nan, dtype=np.float32)
    for i in range(t.shape[0]):
        ok = np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        out[i, ok] = _pct_ranks(t[i][ok]).astype(np.float32)
    return out


def cross_section_zscores(target, min_names=50):
    """与 rank 同一掩码下的横截面 z-score (总体标准差), float32 [S, N]。"""
    t = _section_matrix(target, "target")
    out = np.full(t.shape, np.nan, dtype=np.float32)
    for i in range(t.shape[0]):
        ok = np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        v = t[i][ok]
        out[i, ok] = ((v - v.mean()) / (v.std() + 1e-12)).astype(np.float32)
    return out


def section_rank_ic(pred, target, sections, min_names=50):
    """逐 section 的 rank IC 均值与 IC_IR。

    每个 section 取 pred 与 target 都有限的股票, 少于 `min_names` 只时跳过;
    IC 是两份掩码向量的 rank 的 Pearson 相关 (等价于 Spearman)。方差为 0 的
    section 没有相关系数, 同样跳过。IC_IR = 均值 / (总体标准差 + 1e-12),
    没有任何有效 section 时返回 (nan, nan)。

    `sections` 只作为日志标签, 与 pred 的行一一对应, 不参与计算。
    """
    p = _section_matrix(pred, "pred")
    t = _section_matrix(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"pred {p.shape} 与 target {t.shape} 形状不一致")
    if sections is not None and len(sections) != p.shape[0]:
        raise ValueError(f"sections 长度 {len(sections)} 与 pred 行数 {p.shape[0]} 不一致")

    ics = []
    for i in range(p.shape[0]):
        ok = np.isfinite(p[i]) & np.isfinite(t[i])
        if ok.sum() < min_names:
            continue
        a = _pct_ranks(p[i][ok])
        b = _pct_ranks(t[i][ok])
        sa, sb = a.std(), b.std()
        if sa < 1e-12 or sb < 1e-12:
            continue
        ics.append(float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)))
    if not ics:
        return float("nan"), float("nan")
    arr = np.asarray(ics, dtype=np.float64)
    return float(arr.mean()), float(arr.mean() / (arr.std() + 1e-12))


def turnover(scores):
    """相邻 section 之间横截面百分位排名的平均绝对变化。

    每对相邻 section 只取两行都有限的股票, 少于 2 只的配对跳过; 返回所有
    有效配对的均值, 没有有效配对时返回 nan。只用于记录, 不参与 epoch 选择。
    """
    s = _section_matrix(scores, "scores")
    changes = []
    for i in range(s.shape[0] - 1):
        ok = np.isfinite(s[i]) & np.isfinite(s[i + 1])
        if ok.sum() < 2:
            continue
        changes.append(float(np.abs(_pct_ranks(s[i][ok]) - _pct_ranks(s[i + 1][ok])).mean()))
    if not changes:
        return float("nan")
    return float(np.mean(changes))


# ==== 8. 训练 ====


def rank_average(preds, min_names=1):
    """按 section 对各模型的预测做百分位 rank 再平均。训练和推理共用这一个口径。"""
    arrs = [np.asarray(p, dtype=np.float64) for p in preds]
    if not arrs:
        raise ValueError("rank_average 至少需要一个模型的预测")
    acc = np.zeros(arrs[0].shape, dtype=np.float64)
    for p in arrs:
        acc += cross_section_ranks(p, min_names=min_names)
    return acc / len(arrs)


def fit_ensemble(accessor, targets, config, log=print):
    """训练集成模型的唯一实现。

    accessor(i) 返回第 i 个 section 的 [L, 股票, 特征] float32 窗口, 本函数不
    关心数据从哪里来。targets 是
    {"y": [S, 股票], "sections": [S], "train": idx, "val": idx, "train_sub": idx}。

    损失、种子循环、按验证集 IC_IR 保留 best epoch、rank 平均集成都在这里。
    turnover 只记录, 从不参与 epoch 选择。

    返回 (models, metrics), metrics = {"val_ic", "val_ir", "turnover",
    "n_val_sections"}。
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = int(config["seq_len"])
    ksec = int(config["ksec"])
    n_feat = int(config.get("n_feat") or len(config.get("features") or FEATS))
    wdecay = float(config.get("weight_decay", 1e-4))

    y = np.asarray(targets["y"], dtype=np.float32)
    sections = np.asarray(targets["sections"])
    tr = np.asarray(targets["train"], dtype=int)
    va = np.asarray(targets["val"], dtype=int)
    tr_sub = np.asarray(targets["train_sub"], dtype=int)
    Yr = cross_section_ranks(y)
    Yz = cross_section_zscores(y)

    def get(i):
        x = np.ascontiguousarray(accessor(int(i))).transpose(1, 0, 2)
        r = torch.from_numpy(np.ascontiguousarray(Yr[int(i)])).to(dev)
        z = torch.from_numpy(np.ascontiguousarray(Yz[int(i)])).to(dev)
        return (torch.from_numpy(np.ascontiguousarray(x)).to(dev),
                torch.nan_to_num(r), torch.nan_to_num(z), torch.isfinite(r))

    def predict(model, secs):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in secs:
                x, _, _, _ = get(i)
                preds.append(model(x).cpu().numpy())
        return np.stack(preds)

    def report(pred, secs):
        ic, ir = section_rank_ic(pred, y[secs], sections[secs])
        return ic, ir, turnover(pred)

    models = []
    for seed in config["seeds"]:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        model = SeqModel(n_feat=n_feat, seq_len=seq_len, d_model=int(config["d_model"]),
                         nhead=int(config["nhead"]), nlayers=int(config["nlayers"]),
                         dropout=float(config["dropout"])).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]),
                                weight_decay=wdecay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, int(config["epochs"]) * int(config["steps"]))
        starts = np.arange(len(tr) - ksec)
        best_ir, best_state = -9.0, None
        for ep in range(int(config["epochs"])):
            model.train()
            rng = np.random.default_rng(int(seed) * 100 + ep)
            pick = rng.choice(starts, size=min(int(config["steps"]), len(starts)),
                              replace=False)
            for st in pick:
                chunk = tr[st:st + ksec]
                xs, rs, zs, ms = zip(*[get(i) for i in chunk])
                xs = torch.stack(xs); rs = torch.stack(rs)
                zs = torch.stack(zs); ms = torch.stack(ms)
                pred = model(xs)
                pc = pred - (pred * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
                yc = rs - (rs * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
                num = (pc * yc * ms).sum(1)
                den = (pc.pow(2) * ms).sum(1).sqrt() * (yc.pow(2) * ms).sum(1).sqrt() + 1e-6
                loss = (1 - num / den).mean() + float(config["w_mse"]) * (
                    ((pred - zs) ** 2 * ms).sum() / ms.sum().clamp(min=1))
                if float(config["w_to"]) > 0 and ksec > 1:
                    scale = pred.std(1, keepdim=True).clamp(min=1e-6)
                    loss = loss + float(config["w_to"]) * (
                        ((pred[1:] - pred[:-1]).abs() * ms[1:] / scale[1:]).sum()
                        / ms[1:].sum().clamp(min=1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            ic, ir, to = report(predict(model, va), va)
            tric, _, _ = report(predict(model, tr_sub), tr_sub)
            log(f"seed {seed} epoch {ep + 1} trainIC {tric:.4f} valIC {ic:.4f} "
                f"valIR {ir:.3f} turnover {to:.4f}")
            if ir > best_ir:
                best_ir = ir
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        models.append(model)

    ens = rank_average([predict(m, va) for m in models])
    val_ic, val_ir = section_rank_ic(ens, y[va], sections[va])
    metrics = {"val_ic": float(val_ic), "val_ir": float(val_ir),
               "turnover": float(turnover(ens)), "n_val_sections": int(len(va))}
    log(f"集成 valIC {metrics['val_ic']:.4f} valIR {metrics['val_ir']:.3f} "
        f"turnover {metrics['turnover']:.4f} sections {metrics['n_val_sections']}")
    return models, metrics


def main(datasources, start_date, end_date):
    """加载提交的 checkpoint, 在注入的区间上推理出因子。"""
    # 延迟导入: e2e_pipeline 在模块级 import 本模块的指标, 这里反向 import 会成环。
    from e2e_pipeline import MODEL_PATH, predict_factor

    return predict_factor(datasources, start_date, end_date, MODEL_PATH)


def train_and_save(*args, **kwargs):
    """过渡 shim: ticket 8 之前转发到 e2e_pipeline 的训练入口。"""
    from e2e_pipeline import train_and_save as legacy_train_and_save

    return legacy_train_and_save(*args, **kwargs)
