"""平台注入数据源的解析与股票池截面查询。"""

import re

import dai
import pandas as pd

POOL_TABLE = "cpt_jyc_2026_instruments"

_SOURCE_ALIASES = {
    "bar1m": ("bar1m", "1m"),
    "bar5m": ("bar5m", "5m"),
    "bar15m": ("bar15m", "15m"),
    "bar30m": ("bar30m", "30m"),
    "instruments": ("instruments", "instrument", "universe", "pool"),
    "vwap": ("vwap", "label"),
    "pool": ("instruments", "instrument", "universe", "pool"),
}

_TABLE_NAME_ATTRS = ("table", "table_name", "name", "id", "identifier", "source", "value", "path")


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _table_name(value):
    """把 datasources 的一个值归一成可用于 SQL 的表名; 无法识别时返回 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace").strip() or None
    if isinstance(value, dict):
        if hasattr(value, "get"):
            for key in _TABLE_NAME_ATTRS:
                inner = value.get(key)
                if inner:
                    return str(inner).strip()
            strings = [v for v in value.values() if isinstance(v, str) and v.strip()]
            if len(strings) == 1:
                return strings[0].strip()
    for attr in _TABLE_NAME_ATTRS:
        inner = getattr(value, attr, None)
        if inner:
            return str(inner).strip()
    text = str(value).strip()
    if text and text.lower() not in ("none", "nan", "<none>") and not text.startswith("<"):
        return text
    return None


def _iter_sources(datasources):
    """把平台注入的 datasources 展开成 [(键, 表名), ...]。"""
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
        name = _table_name(v)
        if name:
            out.append(("" if k is None else str(k), name))
    return out


def _alias_hit(alias, text):
    """数字开头的 alias 不能紧跟在前一位数字后面。"""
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
    """从注入的 datasources 里解析逻辑数据源对应的物理表名。"""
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


def section_frame(datasources, start, end, instruments=None, cfg=None):
    """比赛的截面时点表 (date, instrument), 按日期和股票排序去重。"""
    if cfg is None:
        from .config import TRAIN_CONFIG

        cfg = TRAIN_CONFIG
    table = resolve_table(datasources, cfg["datasources"]["instruments"]) or POOL_TABLE
    filters = {"date": [start, end]}
    if instruments is not None:
        filters["instrument"] = list(instruments)
    sec = dai.query(f"SELECT date, instrument FROM {table}", filters=filters).df()
    sec["date"] = pd.to_datetime(sec["date"])
    return (sec.drop_duplicates(["date", "instrument"])
               .sort_values(["date", "instrument"])
               .reset_index(drop=True))
