"""端到端流水线: 数据加载 -> 截面张量 -> 训练 -> 推理出因子。

提交约束
--------
- `main(datasources, start_date, end_date)` 只做推理, 权重来自随包提交的 JSON。
- 私榜阶段平台用 `train_and_save(datasources)` 在隔离环境从零重训, 因此这里所有
  随机性都由种子固定, 训练不依赖外部网络或本地中间文件。
- 只使用计算时点及此前可获得的信息; 训练/验证的时间区间互不重叠。
"""

import json
import os
import re
import time

import dai
import numpy as np
import pandas as pd
import torch

from e2e_model import (
    FEATS, SEQ_LEN, SNAPSHOT_COLS, SECTION_TIMES, SeqModel, build_bar_features,
    cs_normalize_per_time, load_weights, save_weights,
)

HP = dict(seq_len=SEQ_LEN, d_model=64, nhead=4, nlayers=2, dropout=0.2, w_mse=1.0,
          w_to=0.3, epochs=8, steps=400, ksec=8, lr=1e-3, seeds=(0, 1, 2),
          train_start="2020-01-01 00:00:00", train_end="2024-12-31 23:59:59",
          buffer_days=20)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transformer_model.json")

# 平台注入的 datasources 才是唯一数据来源: 行情/标签表只从注入的映射里解析,
# 绝不回退到正式环境的表名 (验证集环境没有这些表的权限)。
_ENV_INSTRUMENTS = "JYC_INSTRUMENTS_TABLE"
_ENV_VWAP = "JYC_VWAP_TABLE"

# 每个逻辑数据源可接受的键名/表名片段 (统一转成小写字母数字后做匹配)
_SOURCE_ALIASES = {
    "bar30m": ("bar30m", "30m"),
    "bar1m": ("bar1m", "1m"),
    "instruments": ("instruments", "instrument", "universe", "pool"),
    "vwap": ("vwap", "label"),
}

# 端到端赛道供下载的 e2e_* 表只有 28 列: 没有 instrument (只有 instrument_id)、
# 没有 pre_close、盘口只有 3 档, 价格/金额是分, 缺失值为 -1。下面用于把这种表
# 归一成和全字段表相同的 SNAPSHOT_COLS, 推理路径因此可以共用。
_REDUCED_BAR_COLS = [
    "adjust_factor", "open", "high", "low", "close", "deal_number", "volume", "amount",
    "ask_price1", "ask_price2", "ask_price3",
    "bid_price1", "bid_price2", "bid_price3",
    "ask_volume1", "ask_volume2", "ask_volume3",
    "bid_volume1", "bid_volume2", "bid_volume3",
    "ask_num_orders1", "ask_num_orders2", "ask_num_orders3",
    "bid_num_orders1", "bid_num_orders2", "bid_num_orders3",
]
_REDUCED_PRICE_COLS = [
    "open", "high", "low", "close", "amount",
    "ask_price1", "ask_price2", "ask_price3",
    "bid_price1", "bid_price2", "bid_price3",
]
_INSTRUMENT_MAP = None
_BAR_SCHEMA = {}


def _instrument_map():
    """instrument_id -> instrument, 从全字段开发表生成, 同一 ID 跨年份稳定。"""
    global _INSTRUMENT_MAP
    if _INSTRUMENT_MAP is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instrument_map.json")
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        _INSTRUMENT_MAP = {str(k): int(v) for k, v in raw.items()}
    return _INSTRUMENT_MAP


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _iter_sources(datasources):
    """把平台传入的 datasources 统一成 [(键, 表名), ...]。"""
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


def _table(datasources, key, default=None, required=False):
    """从注入的 datasources 里解析逻辑数据源对应的表名。

    先按语义键精确匹配, 再按键名/表名里的片段匹配, 兼容平台把表名直接当键
    (例如 {'stock_bar1m': '..._val_stock_bar1m'}) 以及只注入部分表的情况。
    找不到时用 default (只用于股票池这类元数据表); required=True 则直接报错,
    避免静默去读正式环境里没有权限的表。
    """
    items = _iter_sources(datasources)
    want = _norm(key)
    for k, v in items:
        if _norm(k) == want:
            return v
    for alias in _SOURCE_ALIASES[key]:
        a = _norm(alias)
        for k, v in items:
            if a and (a in _norm(k) or a in _norm(v)):
                return v
    if default is not None:
        print(f"[warn] datasources 未提供 {key}, 使用 {default}", flush=True)
        return default
    if required:
        keys = ", ".join(f"{k}={v}" for k, v in items) or "<空>"
        raise KeyError(f"datasources 缺少 {key} 表 (平台注入: {keys}); "
                       f"不会自动读取正式环境的数据表")
    return None


def section_frame(datasources, sd, ed, insts=None):
    """比赛的 30 分钟截面时点表 (date, instrument)。"""
    # 股票池是元数据, 公榜/私榜一致; 平台没注入时才回退到比赛的股票池表。
    t = _table(datasources, "instruments", default=os.environ.get(_ENV_INSTRUMENTS, "cpt_jyc_2026_instruments"))
    filters = {"date": [sd, ed]}
    if insts is not None:
        filters["instrument"] = insts
    sec = dai.query(f"SELECT date, instrument FROM {t}", filters=filters).df()
    sec["date"] = pd.to_datetime(sec["date"])
    return sec.drop_duplicates(["date", "instrument"]).sort_values(["date", "instrument"])


def _prepare_e2e(b, insts):
    """把 28 列的 e2e 裁剪表补齐成和全字段表一致的 SNAPSHOT_COLS。

    - instrument_id 用随包提交的 instrument_map.json 映射成 instrument
    - 价格/金额从分转成元, 缺失值 -1 转 NaN
    - 盘口 3 档补成 5 档 (4/5 档价格沿用 3 档, 量与委托笔数在 3/4/5 档均分)
    - pre_close 用上一交易日最后一根 close, 并按 adjust_factor 变化调整
    """
    inv = {v: k for k, v in _instrument_map().items()}
    b = b.copy()
    b["instrument"] = b["instrument_id"].map(inv)
    b = b.dropna(subset=["instrument"])
    b["instrument"] = b["instrument"].astype(str)
    if insts is not None and len(insts):
        b = b[b["instrument"].isin(set(insts))]
    b["date"] = pd.to_datetime(b["date"])

    for c in _REDUCED_PRICE_COLS:
        b[c] = b[c].astype("float64") / 100.0
        b.loc[b[c] < 0, c] = np.nan
    for c in ("volume", "deal_number"):
        b[c] = b[c].astype("float64")
        b.loc[b[c] < 0, c] = np.nan

    for side in ("ask", "bid"):
        for i in (4, 5):
            b[f"{side}_price{i}"] = b[f"{side}_price3"]
            b[f"{side}_volume{i}"] = b[f"{side}_volume3"] / 3.0
            b[f"{side}_num_orders{i}"] = b[f"{side}_num_orders3"] / 3.0
        b[f"{side}_volume3"] = b[f"{side}_volume3"] / 3.0
        b[f"{side}_num_orders3"] = b[f"{side}_num_orders3"] / 3.0

    b = b.sort_values(["instrument", "date"], kind="mergesort").reset_index(drop=True)
    day = b["date"].dt.normalize()
    g = b.groupby("instrument", sort=False)
    prev_close = g["close"].shift(1)
    prev_adj = g["adjust_factor"].shift(1)
    first = b.groupby(["instrument", day], sort=False).head(1).index
    pre = pd.Series(np.nan, index=b.index)
    ratio = pd.Series(1.0, index=b.index)
    pre.loc[first] = prev_close.loc[first].to_numpy()
    ratio.loc[first] = (b.loc[first, "adjust_factor"] / prev_adj.loc[first]).to_numpy()
    pre = pre * ratio
    b["pre_close"] = pre.groupby([b["instrument"], day], sort=False).transform("ffill")
    b["pre_close"] = b["pre_close"].fillna(b["open"])
    return b[["date", "instrument"] + SNAPSHOT_COLS]


def _query_full(table, sd, ed, insts):
    cols = ",".join(["date", "instrument"] + SNAPSHOT_COLS)
    b = dai.query(f"SELECT {cols} FROM {table}", filters={"date": [sd, ed], "instrument": insts}).df()
    if len(b):
        b["date"] = pd.to_datetime(b["date"])
    return b


def _query_reduced(table, sd, ed):
    # instrument_id 不支持放在 filters 里 (会触发 BigDB 断言), 只按日期过滤;
    # e2e 表本身只含比赛股票池, 行数可控。
    cols = ",".join(["date", "instrument_id"] + _REDUCED_BAR_COLS)
    b = dai.query(f"SELECT {cols} FROM {table}", filters={"date": [sd, ed]}).df()
    if len(b):
        b["date"] = pd.to_datetime(b["date"])
    return b


def _query_bars(table, sd, ed, insts):
    """返回 (raw, schema)。优先按全字段表查; 列缺失时改查 e2e 裁剪表。

    表结构只探测一次, 之后按月分块的查询直接走已确认的分支。
    """
    schema = _BAR_SCHEMA.get(table)
    if schema is None:
        try:
            b = _query_full(table, sd, ed, insts)
            _BAR_SCHEMA[table] = "full"
            return b, "full"
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {table} 不是全字段表({exc!r}), 尝试 e2e 裁剪表", flush=True)
            _BAR_SCHEMA[table] = "e2e"
    if schema == "full":
        return _query_full(table, sd, ed, insts), "full"
    return _query_reduced(table, sd, ed), "e2e"


def load_bars(datasources, sd, ed, insts):
    """返回 (bars, source)。优先注入的 30 分钟表; 没有则由注入的 1 分钟表聚合。

    评测表由平台通过 datasources 逻辑名注入, 物理名会随公榜/私榜切换。评测表是
    云端 stock schema (有 instrument/pre_close/5 档), 代码先按它查; 如果在本地用
    下载的 e2e 裁剪表调试, 再回退到 28 列 schema。两种 schema 都归一成同一套特征。
    """
    t30 = _table(datasources, "bar30m")
    if t30:
        try:
            b, schema = _query_bars(t30, sd, ed, insts)
            if len(b):
                if schema == "e2e":
                    b = _prepare_e2e(b, insts)
                return b, f"30m-{schema}"
            print(f"[warn] 30 分钟表 {t30} 在区间内为空, 回退到 1 分钟聚合", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 30 分钟表 {t30} 不可用({exc!r}), 回退到 1 分钟聚合", flush=True)
    return _agg_from_1m(datasources, sd, ed, insts), "1m"


def _aggregate_1m(b1, reduced):
    """把 1 分钟 bar 按截面时点聚合成 30 分钟 bar (保留原始 schema 的列)。"""
    key = "instrument_id" if reduced else "instrument"
    cols = _REDUCED_BAR_COLS if reduced else SNAPSHOT_COLS
    b1 = b1.sort_values([key, "date"], kind="mergesort").reset_index(drop=True)
    day = b1["date"].dt.normalize()
    offs = np.array([pd.Timedelta(hours=int(h[:2]), minutes=int(h[3:])).value for h in SECTION_TIMES], dtype="int64")
    tod = (b1["date"] - day).to_numpy().astype("datetime64[ns]").astype("int64")
    idx = np.searchsorted(offs, tod, side="left")
    ok = idx < len(offs)
    b1 = b1.loc[ok].copy()
    b1["date"] = day.to_numpy()[ok] + offs[idx[ok]].astype("timedelta64[ns]")
    b1 = b1.sort_values([key, "date"], kind="mergesort")
    g = b1.groupby([key, "date"], sort=False)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "amount": g["amount"].sum(),
        "deal_number": g["deal_number"].sum(),
    })
    for c in cols:
        if c not in out.columns:
            out[c] = g[c].last()
    out = out.reset_index()
    return out


def _agg_from_1m(datasources, sd, ed, insts):
    """把 1 分钟 bar 聚合成截面 30 分钟 bar。

    每个截面 t 的窗口是 (t-30min, t]; 按月分块查询以控制内存, 聚合后再统一
    推导 pre_close, 避免各月第一天缺上一交易日收盘。
    """
    t1 = _table(datasources, "bar1m", required=True)
    start, end = pd.Timestamp(sd).normalize(), pd.Timestamp(ed)
    pieces, schema = [], None
    while start <= end:
        chunk_end = min(start + pd.DateOffset(months=1), end)
        raw, sch = _query_bars(t1, start.strftime("%Y-%m-%d %H:%M:%S"),
                               chunk_end.strftime("%Y-%m-%d %H:%M:%S"), insts)
        if len(raw):
            pieces.append(_aggregate_1m(raw, reduced=(sch == "e2e")))
            schema = sch
        start = chunk_end + pd.Timedelta(seconds=1)
    if not pieces:
        return pd.DataFrame(columns=["date", "instrument"] + SNAPSHOT_COLS)
    key = "instrument_id" if schema == "e2e" else "instrument"
    out = pd.concat(pieces, ignore_index=True).drop_duplicates([key, "date"])
    if schema == "e2e":
        out = _prepare_e2e(out, insts)
    else:
        out["instrument"] = out["instrument"].astype(str)
    return out[["date", "instrument"] + SNAPSHOT_COLS]


def build_tensor(bars, sec, insts):
    """稠密张量 [T, N, F] (按截面时点横截面标准化) 与截面到时间轴的映射。

    标准化按时间分块进行, 避免在大区间上多占一份完整副本的内存。
    """
    feat = build_bar_features(bars)
    times = np.sort(pd.Index(bars["date"].unique()).values)
    tidx = pd.Series(np.arange(len(times)), index=pd.Index(times))
    iidx = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    fcols = feat[FEATS].to_numpy(dtype=np.float32)
    fcols[~np.isfinite(fcols)] = np.nan
    ri = feat["date"].map(tidx).to_numpy()
    ci = feat["instrument"].map(iidx)
    keep = ci.notna().to_numpy()
    del feat
    X = np.full((len(times), len(insts), len(FEATS)), np.nan, dtype=np.float32)
    X[ri[keep], ci.to_numpy()[keep].astype(int), :] = fcols[keep]
    chunk = 512
    for i in range(0, len(times), chunk):
        blk = X[i:i + chunk]
        mu = np.nanmean(blk, axis=1, keepdims=True)
        sd = np.nanstd(blk, axis=1, keepdims=True)
        blk -= mu
        blk /= (sd + 1e-6)
        np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    sec_t = sec["date"].to_numpy()
    sec_tidx = np.searchsorted(times, sec_t, side="right") - 1
    return X, sec, sec_tidx


def make_targets(label, sec, insts):
    iidx = pd.Series(np.arange(len(insts)), index=pd.Index(insts))
    Y = np.full((len(sec), len(insts)), np.nan, dtype=np.float32)
    sid = pd.Series(np.arange(len(sec)), index=pd.Index(sec["date"].unique()))
    la = label.copy()
    la["date"] = pd.to_datetime(la["date"])
    si = la["date"].map(sid)
    ii = la["instrument"].map(iidx)
    ok = si.notna() & ii.notna() & la["vwap_return"].notna()
    Y[si[ok].to_numpy().astype(int), ii[ok].to_numpy().astype(int)] = la["vwap_return"].to_numpy()[ok].astype(np.float32)
    return Y


def _ranks(Y):
    Yr = np.full_like(Y, np.nan)
    Yz = np.full_like(Y, np.nan)
    for i in range(Y.shape[0]):
        row = Y[i]
        ok = np.isfinite(row)
        if ok.sum() < 50:
            continue
        r = row[ok]
        Yz[i, ok] = (r - r.mean()) / (r.std() + 1e-12)
        Yr[i, ok] = pd.Series(r).rank(pct=True).to_numpy() - 0.5
    return Yr, Yz


def train_and_save(datasources, model_path=None, hp=None, val_start="2022-01-01",
                   val_end="2022-03-01", log=print):
    """在训练区间上从零训练并保存 JSON 权重。"""
    cfg = dict(HP)
    cfg.update(hp or {})
    model_path = model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "transformer_model.json")
    sd, ed = cfg["train_start"], cfg["train_end"]
    data_end = cfg.get("data_end") or max(pd.Timestamp(ed), pd.Timestamp(val_end)).strftime("%Y-%m-%d %H:%M:%S")
    buf = (pd.Timestamp(sd) - pd.Timedelta(days=cfg["buffer_days"])).strftime("%Y-%m-%d")
    insts = sorted(section_frame(datasources, sd, data_end, None)["instrument"].unique().tolist())
    sec = section_frame(datasources, sd, data_end, insts)
    bars, src = load_bars(datasources, buf, data_end, insts)
    log(f"bars {len(bars)} source={src} instruments={len(insts)} 区间 {sd}~{data_end}")
    X, sec, sec_tidx = build_tensor(bars, sec, insts)
    vwap_table = _table(datasources, "vwap", default=os.environ.get(_ENV_VWAP, ""))
    if not vwap_table:
        raise KeyError("datasources 缺少 vwap 标签表; 训练无法构造目标")
    lb = dai.query(f"SELECT date, instrument, vwap_return FROM {vwap_table}",
                   filters={"date": [sd, data_end], "instrument": insts}).df()
    Y = make_targets(lb, sec, insts)
    Yr, Yz = _ranks(Y)
    valid = np.isfinite(sec_tidx) & (sec_tidx >= cfg["seq_len"] - 1)
    tr = np.where(valid & (sec["date"] < val_start))[0]
    va = np.where(valid & (sec["date"] >= val_start) & (sec["date"] <= val_end))[0]
    log(f"train sections {len(tr)} valid sections {len(va)}")
    xr = np.arange(len(sec))
    tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)] if len(tr) > 40 else tr

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get(i, st):
        t = int(sec_tidx[i])
        x = np.ascontiguousarray(X[t - cfg["seq_len"] + 1:t + 1].transpose(1, 0, 2))
        return (torch.from_numpy(x).to(dev), torch.nan_to_num(torch.from_numpy(Yr[i]).to(dev)),
                torch.nan_to_num(torch.from_numpy(Yz[i]).to(dev)), torch.isfinite(torch.from_numpy(Yr[i]).to(dev)))

    def evaluate(model, secs):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in secs:
                x, _, _, _ = get(i, 0)
                preds.append(model(x).cpu().numpy())
        P = np.stack(preds)
        ics = []
        for j, i in enumerate(secs):
            ok = np.isfinite(Yr[i])
            if ok.sum() < 50:
                continue
            p = pd.Series(P[j][ok]).rank().to_numpy()
            y = pd.Series(Yr[i][ok]).rank().to_numpy()
            ics.append(np.corrcoef(p, y)[0, 1])
        ics = np.array(ics)
        return float(ics.mean()), float(ics.mean() / (ics.std() + 1e-12))

    models = []
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SeqModel(seq_len=cfg["seq_len"], d_model=cfg["d_model"], nhead=cfg["nhead"],
                         nlayers=cfg["nlayers"], dropout=cfg["dropout"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * cfg["steps"])
        starts = np.arange(len(tr) - cfg["ksec"])
        best = (-9, None)
        for ep in range(cfg["epochs"]):
            model.train()
            rng = np.random.default_rng(seed * 100 + ep)
            pick = rng.choice(starts, size=min(cfg["steps"], len(starts)), replace=False)
            for st in pick:
                chunk = tr[st:st + cfg["ksec"]]
                xs, rs, zs, ms = zip(*[get(i, st) for i in chunk])
                xs = torch.stack(xs); rs = torch.stack(rs); zs = torch.stack(zs); ms = torch.stack(ms)
                pred = model(xs)
                pc = pred - (pred * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
                yc = rs - (rs * ms).sum(1, keepdim=True) / ms.sum(1, keepdim=True).clamp(min=1)
                num = (pc * yc * ms).sum(1)
                den = (pc.pow(2) * ms).sum(1).sqrt() * (yc.pow(2) * ms).sum(1).sqrt() + 1e-6
                loss = (1 - num / den).mean() + cfg["w_mse"] * ((pred - zs) ** 2 * ms).sum() / ms.sum().clamp(min=1)
                if cfg["w_to"] > 0 and cfg["ksec"] > 1:
                    scale = pred.std(1, keepdim=True).clamp(min=1e-6)
                    loss = loss + cfg["w_to"] * ((pred[1:] - pred[:-1]).abs() * ms[1:] / scale[1:]).sum() / ms[1:].sum().clamp(min=1)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            ic, ir = evaluate(model, va)
            tric, _ = evaluate(model, tr_sub)
            log(f"seed {seed} epoch {ep + 1} trainIC {tric:.4f} valIC {ic:.4f} valIR {ir:.3f}")
            if ir > best[0]:
                best = (ir, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[1])
        models.append(model)
    save_weights(models, model_path, extra={"hp": {k: (list(v) if isinstance(v, tuple) else v)
                                                   for k, v in cfg.items()},
                                            "source": src,
                                            "val_ic_ir": best[0]})
    log(f"模型已保存 {model_path}")
    return model_path


def predict_factor(datasources, start_date, end_date, model_path, hp=None, log=print):
    """推理: 返回 ['date','instrument','factor'], 已与比赛股票池对齐。"""
    cfg = dict(HP)
    cfg.update(hp or {})
    insts = sorted(section_frame(datasources, start_date, end_date, None)["instrument"].unique().tolist())
    sec = section_frame(datasources, start_date, end_date, insts)
    buf = (pd.Timestamp(start_date) - pd.Timedelta(days=cfg["buffer_days"])).strftime("%Y-%m-%d")
    bars, src = load_bars(datasources, buf, end_date, insts)
    X, sec, sec_tidx = build_tensor(bars, sec, insts)
    models, payload = load_weights(model_path)
    L = payload.get("seq_len", cfg["seq_len"])
    sec = sec.reset_index(drop=True)
    dates = pd.to_datetime(sec["date"])
    uniq = pd.Index(dates.unique())
    # 每个截面取一行代表, 得到该截面对应的 bar 时点
    first_row = pd.Series(np.arange(len(sec)), index=dates).groupby(level=0).first()
    sec_bar = sec_tidx[first_row.reindex(uniq).to_numpy().astype(int)]
    valid = np.isfinite(sec_bar) & (sec_bar >= L - 1)
    log(f"推理 source={src} sections={len(uniq)} valid={int(valid.sum())}")
    scores = np.full((len(uniq), len(insts)), np.nan, dtype=np.float64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models:
        m.to(dev)
    for k in np.where(valid)[0]:
        t = int(sec_bar[k])
        x = np.ascontiguousarray(X[t - L + 1:t + 1].transpose(1, 0, 2))
        xt = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            acc = np.zeros(len(insts), dtype=np.float64)
            for m in models:
                acc += m(xt).cpu().numpy()
        scores[k] = pd.Series(acc / len(models)).rank(pct=True).to_numpy()

    dmap = pd.Series(np.arange(len(uniq)), index=uniq)
    ii = pd.Series(np.arange(len(insts)), index=insts)
    d_row = dmap.reindex(dates).to_numpy()
    i_row = ii.reindex(sec["instrument"]).to_numpy()
    keep = np.isfinite(d_row) & np.isfinite(i_row)
    d_ok = d_row[keep].astype(int)
    i_ok = i_row[keep].astype(int)
    vals = scores[d_ok, i_ok]
    good = np.isfinite(vals)
    out = pd.DataFrame({"date": dates.to_numpy()[keep][good],
                        "instrument": sec["instrument"].to_numpy()[keep][good],
                        "factor": vals[good]})
    out = out.drop_duplicates(["date", "instrument"])
    log(f"因子输出 rows={len(out)} sections={out['date'].nunique()}")
    return out.sort_values(["date", "instrument"]).reset_index(drop=True)
