"""全字段 30 分钟 bar 加载及 1 分钟聚合回退。"""

import dai
import numpy as np
import pandas as pd

from .datasources import resolve_table

SNAPSHOT_COLS = [
    "pre_close", "open", "high", "low", "close", "deal_number", "volume", "amount",
    "ask_price1", "ask_price2", "ask_price3", "ask_price4", "ask_price5",
    "bid_price1", "bid_price2", "bid_price3", "bid_price4", "bid_price5",
    "ask_volume1", "ask_volume2", "ask_volume3", "ask_volume4", "ask_volume5",
    "bid_volume1", "bid_volume2", "bid_volume3", "bid_volume4", "bid_volume5",
    "ask_num_orders1", "ask_num_orders2", "ask_num_orders3", "ask_num_orders4", "ask_num_orders5",
    "bid_num_orders1", "bid_num_orders2", "bid_num_orders3", "bid_num_orders4", "bid_num_orders5",
]

PRE_CLOSE_FACTOR = "adjust_factor"


def _section_offsets(section_times):
    return np.array([(int(t[:2]) * 3600 + int(t[3:6]) * 60) * 1_000_000_000
                     for t in section_times], dtype="int64")


def _day_ns(stamps):
    return (pd.DatetimeIndex(stamps).normalize()
            .to_numpy().astype("datetime64[ns]").astype("int64"))


def _map_minute_sections(stamps, section_times):
    """分钟时间戳到当日截面的唯一映射, 返回 (day, offs, idx, keep)。"""
    stamps = pd.DatetimeIndex(pd.to_datetime(stamps))
    offs = _section_offsets(section_times)
    if len(stamps) == 0:
        empty = np.array([], dtype="int64")
        return empty, offs, empty, np.array([], dtype=bool)
    day = _day_ns(stamps)
    tod = stamps.to_numpy().astype("datetime64[ns]").astype("int64") - day
    idx = np.searchsorted(offs, tod, side="left")
    return day, offs, idx, idx < len(offs)


def _section_ends(stamps, section_times):
    day, offs, idx, keep = _map_minute_sections(stamps, section_times)
    if not keep.any():
        return np.array([], dtype="datetime64[ns]")
    ends = day[keep] + offs[idx[keep]]
    return np.unique(ends.astype("datetime64[ns]"))


class BarSchemaError(ValueError):
    """注入的表不是全字段结构; 不能悄悄降级到 1 分钟表。"""


def _require_full_schema(frame, table, extra=()):
    missing = [c for c in ["instrument"] + SNAPSHOT_COLS + list(extra)
               if c not in frame.columns]
    if missing:
        raise BarSchemaError(
            f"表 {table} 不是全字段 bar 表, 缺少 {', '.join(missing)}; "
            f"只接受 date, instrument 加 {len(SNAPSHOT_COLS)} 个快照列的全字段结构")


def _query_bar_rows(table, start, end, instruments, extra_cols=()):
    wanted = ["date", "instrument"] + SNAPSHOT_COLS + list(extra_cols)
    filters = {"date": [start, end]}
    if instruments is not None and len(instruments):
        filters["instrument"] = list(instruments)
    try:
        frame = dai.query(f"SELECT {','.join(wanted)} FROM {table}", filters=filters).df()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"查询 bar 表 {table} 失败: {exc!r}") from exc
    _require_full_schema(frame, table, extra_cols)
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
    ratio = pd.Series(1.0, index=b.index, dtype="float64")
    ratio.loc[first] = (b.loc[first, PRE_CLOSE_FACTOR].to_numpy()
                        / g[PRE_CLOSE_FACTOR].shift(1).loc[first].to_numpy())
    pre = pre * ratio
    pre = pre.groupby([b["instrument"], day], sort=False).transform("ffill")
    b["pre_close"] = b["pre_close"].fillna(pre).fillna(b["open"])
    return b


def _empty_bars():
    return pd.DataFrame(columns=["date", "instrument"] + SNAPSHOT_COLS)


def _aggregate_1m(raw, section_times):
    """把 1 分钟 bar 按截面结束时刻聚合 (窗口 (t-30min, t])。"""
    if len(raw) == 0:
        return _empty_bars()
    b = raw.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    day, offs, idx, keep = _map_minute_sections(b["date"], section_times)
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
    for c in SNAPSHOT_COLS + [PRE_CLOSE_FACTOR]:
        if c not in out.columns:
            out[c] = g[c].last()
    return out.reset_index()[["date", "instrument"] + SNAPSHOT_COLS + [PRE_CLOSE_FACTOR]]


def load_bars(datasources, start, end, instruments, cfg=None):
    """返回 (bars, source)。优先注入的 30 分钟表; 为空或未注入时由 1 分钟表聚合。"""
    if cfg is None:
        from .config import TRAIN_CONFIG

        cfg = TRAIN_CONFIG
    keys = cfg["datasources"]
    t30 = resolve_table(datasources, keys["bar30m"])
    if t30:
        try:
            bars = _query_bar_rows(t30, start, end, instruments)
        except BarSchemaError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 30 分钟表 {t30} 不可用({exc!r}), 改用 1 分钟聚合", flush=True)
        else:
            if len(bars):
                return bars[["date", "instrument"] + SNAPSHOT_COLS], "30m"
            print(f"[warn] 30 分钟表 {t30} 在区间内为空, 改用 1 分钟聚合", flush=True)
    t1 = resolve_table(datasources, keys["bar1m"], required=True)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    pieces, cursor = [], lo.normalize()
    while cursor <= hi:
        chunk_end = min(cursor + pd.DateOffset(months=1) - pd.Timedelta(seconds=1), hi)
        raw = _query_bar_rows(t1,
                              (cursor - pd.Timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S"),
                              chunk_end.strftime("%Y-%m-%d %H:%M:%S"), instruments,
                              extra_cols=(PRE_CLOSE_FACTOR,))
        if len(raw):
            piece = _aggregate_1m(raw, cfg["section_times"])
            if len(piece):
                pieces.append(piece)
        cursor = chunk_end + pd.Timedelta(seconds=1)
    if not pieces:
        return _empty_bars(), "1m"
    bars = pd.concat(pieces, ignore_index=True).drop_duplicates(["instrument", "date"])
    bars = _fill_pre_close(bars)
    bars = bars[(bars["date"] >= lo) & (bars["date"] <= hi)]
    return bars.reset_index(drop=True)[["date", "instrument"] + SNAPSHOT_COLS], "1m"
