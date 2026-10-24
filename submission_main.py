"""提交入口。

四条约束 (对应 docs/adr/):

- 平台加载随包提交的 checkpoint 后只做推理, 从不重训 (ADR-0005)。
- 训练入口 `train_and_save` 只为复现和合规检查存在, 不参与评分; 评分只走 `main` 加载的
  checkpoint (ADR-0005)。
- 因子列名是 `factor`, 不是规则页写的 `score` (ADR-0004)。
- 包内 `datasources` 是唯一的行情数据来源, 不回退到任何写死的行情表 (ADR-0002)。
"""

import base64
import hashlib
import json
import math
import os
import re
import sys
import warnings
from datetime import datetime

import dai
import numpy as np
import pandas as pd
import torch
from torch import nn

__all__ = ["main", "train_and_save", "MODEL_PATH", "TRAIN_CONFIG"]

# ==== 1. 配置 ====

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(MODULE_DIR, "config.json")
MODEL_PATH = os.path.join(MODULE_DIR, "transformer_model.json")

# config.json 的扁平 schema; 缺任何一项都直接报错, 代码里不留同名默认值。
REQUIRED_KEYS = (
    "seq_len", "d_model", "nhead", "nlayers", "dropout", "weight_decay",
    "w_mse", "w_to", "epochs", "steps", "ksec", "lr", "seeds",
    "train_start", "train_end", "val_start", "val_end", "buffer_days",
    "section_times", "features", "datasources",
    "cross_layers", "pool", "feat_drop", "swa_epochs",
)

DATASOURCE_KEYS = ("bar30m", "bar1m", "instruments", "vwap")

LEVELS = (1, 2, 3, 4, 5)

# 时序编码器的可选结构; 缺省 transformer 是基线 SeqModel, 其余由各 Model 类实现。
ARCHS = ("transformer", "patchtst", "master", "tcn", "ftt", "itransformer", "tsmixer",
         "dualtimesfield")

# 市场状态向量 m 的来源: 取这些特征在同一 bar 上的截面均值 (不做截面标准化),
# 还原被横截面标准化抹掉的指数层面信息。MASTER 只用窗口最后一步的 m 做门控。
MARKET_FEATURES = ("ret1", "rday", "ret5d", "ret20d", "vol20d", "volr",
                   "sprddev", "pos20d", "skew20")


# 由 30 分钟 bar 之外的数据聚合出来的特征: 先由 _intraday_features 计算,
# build_features 只留同名的 NaN 占位, 由 build_tensor 按月合并覆盖。
_INTRADAY_FEATURES = (
    "rv5", "dd5", "mom5", "conc5", "ofi5", "sprd5", "depth5", "trd5",
    "vwap5", "last5", "vrat5", "trend5", "first5", "range5",
)

# 1 分钟 bar 聚合成 30 分钟 bar 的微观结构特征, 由 _micro1m_features 计算,
# 合并路径与 _INTRADAY_FEATURES 相同。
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
    # bar 的时刻位置: 09:25 集合竞价到 15:00 收盘归一到 [0, 1], 另加集合竞价标记。
    # 窗口本身不带时刻信息, 各时段 alpha 结构不同 (09:30 档 IC 明显偏低)。
    names += ["todpos", "isauction"]
    # 多日上下文: 8 根 30 分钟 bar 只有一天, 这些特征把 5/10/20 日窗口显式带进来。
    names += ["ret5d", "ret10d", "ret20d", "vol20d", "pos20d", "volr20",
              "amtr20", "hi20", "lo20", "skew20", "kurt20", "turn20"]
    # 5 分钟 bar 聚合出的日内路径特征, 需要平台注入 bar5m。
    names += list(_INTRADAY_FEATURES)
    # 1 分钟 bar 聚合出的微观结构特征, 需要平台注入 bar1m。
    names += list(_MICRO1M_FEATURES)
    return names


FEATURE_NAMES = feature_names()
BASE_FEATURE_NAMES = tuple(n for n in FEATURE_NAMES
                           if n not in _INTRADAY_FEATURES and n not in _MICRO1M_FEATURES)


def market_feature_names(features):
    """config 特征清单里能当市场状态用的那些, 顺序固定。"""
    chosen = set(features)
    return [n for n in MARKET_FEATURES if n in chosen]


def _config_time(value, name):
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"config {name}={value!r} 不是 ISO 时间") from None


def validate_config(cfg):
    """校验一份 config; 任何一项不合法都抛 ValueError, 不做静默修补。"""
    if not isinstance(cfg, dict):
        raise ValueError(f"config 必须是对象, 收到 {type(cfg).__name__}")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config 缺少键: {', '.join(missing)}")

    for key in ("seq_len", "d_model", "nhead", "nlayers", "epochs", "steps", "ksec"):
        value = cfg[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"config {key} 必须是正整数, 收到 {value!r}")
    if int(cfg["d_model"]) % int(cfg["nhead"]):
        raise ValueError(f"config d_model {cfg['d_model']} 不能被 nhead {cfg['nhead']} 整除")
    if not isinstance(cfg["buffer_days"], int) or isinstance(cfg["buffer_days"], bool) \
            or cfg["buffer_days"] < 0:
        raise ValueError(f"config buffer_days 必须是非负整数, 收到 {cfg['buffer_days']!r}")
    for key in ("cross_layers", "swa_epochs"):
        value = cfg[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"config {key} 必须是非负整数, 收到 {value!r}")
    if cfg["pool"] not in ("mean", "attn"):
        raise ValueError(f"config pool 必须是 mean 或 attn, 收到 {cfg['pool']!r}")
    if "arch" in cfg and cfg["arch"] not in ARCHS:
        raise ValueError(f"config arch 必须是 {' 或 '.join(ARCHS)}, 收到 {cfg['arch']!r}")
    if "gate_beta" in cfg:
        value = cfg["gate_beta"]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"config gate_beta 必须为正数, 收到 {value!r}")
    if cfg.get("arch") == "master":
        # master 的 nlayers 是票内时序层数, cross_layers 是票间 attention 层数;
        # cross_layers=0 是去掉票间 attention 的消融, 不是 MASTER 本体。
        if not market_feature_names(cfg["features"]):
            raise ValueError("config arch=master 需要至少一个市场状态特征 "
                             f"({', '.join(MARKET_FEATURES)})")
    for key in ("patch_len", "patch_stride", "num_frequencies", "num_atoms"):
        if key not in cfg:
            continue
        value = cfg[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"config {key} 必须是正整数, 收到 {value!r}")
    for key in ("freq_cutoff", "sigma_base"):
        if key in cfg and (not isinstance(cfg[key], (int, float))
                           or isinstance(cfg[key], bool) or cfg[key] <= 0):
            raise ValueError(f"config {key} 必须为正数, 收到 {cfg[key]!r}")
    if "tensor_fp16" in cfg and not isinstance(cfg["tensor_fp16"], bool):
        raise ValueError(f"config tensor_fp16 必须是布尔值, 收到 {cfg['tensor_fp16']!r}")
    if "drop_section_times" in cfg:
        drop = cfg["drop_section_times"]
        if not isinstance(drop, (list, tuple)):
            raise ValueError(f"config drop_section_times 必须是列表, 收到 {drop!r}")
        for stamp in drop:
            try:
                datetime.strptime(str(stamp), "%H:%M")
            except ValueError:
                raise ValueError(f"config drop_section_times 含非法时刻 {stamp!r} "
                                 f"(格式 HH:MM)") from None
    if "smooth_w" in cfg:
        value = cfg["smooth_w"]
        if not isinstance(value, (int, float)) or isinstance(value, bool) \
                or not 0.0 <= float(value) < 1.0:
            raise ValueError(f"config smooth_w 必须在 [0, 1), 收到 {value!r}")
    if "recency_half_life_days" in cfg:
        value = cfg["recency_half_life_days"]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"config recency_half_life_days 必须为正数, 收到 {value!r}")
    if "resid_styles" in cfg:
        styles = cfg["resid_styles"]
        if not isinstance(styles, (list, tuple)) or not styles:
            raise ValueError(f"config resid_styles 必须是非空列表, 收到 {styles!r}")
        bad = [s for s in styles if s not in cfg["features"]]
        if bad:
            raise ValueError(f"config resid_styles 含特征清单外的项: {', '.join(map(str, bad))}")
    if "patch_len" in cfg and int(cfg["patch_len"]) > int(cfg["seq_len"]):
        raise ValueError(f"config patch_len {cfg['patch_len']} 不能超过 "
                         f"seq_len {cfg['seq_len']}")
    for key in ("lr", "dropout", "weight_decay", "w_mse", "w_to", "feat_drop"):
        value = cfg[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"config {key} 必须是非负数, 收到 {value!r}")
    if float(cfg["lr"]) <= 0:
        raise ValueError(f"config lr 必须为正数, 收到 {cfg['lr']!r}")
    if not 0.0 <= float(cfg["dropout"]) < 1.0:
        raise ValueError(f"config dropout 必须在 [0, 1), 收到 {cfg['dropout']!r}")
    if not 0.0 <= float(cfg["feat_drop"]) < 1.0:
        raise ValueError(f"config feat_drop 必须在 [0, 1), 收到 {cfg['feat_drop']!r}")

    seeds = cfg["seeds"]
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError(f"config seeds 必须是非空列表, 收到 {seeds!r}")
    for seed in seeds:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"config seeds 必须是非负整数, 收到 {seed!r}")

    times = cfg["section_times"]
    if not isinstance(times, (list, tuple)) or not times:
        raise ValueError("config section_times 必须是非空列表")
    parsed = []
    for stamp in times:
        try:
            parsed.append(datetime.strptime(str(stamp), "%H:%M"))
        except ValueError:
            raise ValueError(f"config section_times 含非法时刻 {stamp!r} (格式 HH:MM)") from None
    if any(b <= a for a, b in zip(parsed, parsed[1:])):
        raise ValueError(f"config section_times 必须严格递增且不重复, 收到 {list(times)!r}")

    features = cfg["features"]
    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("config features 必须是非空列表")
    if len(set(features)) != len(features):
        raise ValueError(f"config features 含重复项: {list(features)!r}")
    unknown = [name for name in features if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"config features 含未知特征 {', '.join(unknown)}; "
                         f"可选特征共 {len(FEATURE_NAMES)} 个")

    train_start = _config_time(cfg["train_start"], "train_start")
    train_end = _config_time(cfg["train_end"], "train_end")
    val_start = _config_time(cfg["val_start"], "val_start")
    val_end = _config_time(cfg["val_end"], "val_end")
    if train_end <= train_start:
        raise ValueError(f"config train_end {cfg['train_end']!r} 必须晚于 "
                         f"train_start {cfg['train_start']!r}")
    if val_end <= val_start:
        raise ValueError(f"config val_end {cfg['val_end']!r} 必须晚于 "
                         f"val_start {cfg['val_start']!r}")
    if val_start <= train_start:
        raise ValueError(f"config val_start {cfg['val_start']!r} 必须晚于 "
                         f"train_start {cfg['train_start']!r}")
    if val_end > train_end:
        raise ValueError(f"config val_end {cfg['val_end']!r} 超出数据区间末端 "
                         f"train_end {cfg['train_end']!r}")
    if "train_data_end" in cfg:
        train_data_end = _config_time(cfg["train_data_end"], "train_data_end")
        if train_data_end < val_end:
            raise ValueError(f"config train_data_end {cfg['train_data_end']!r} 早于 "
                             f"val_end {cfg['val_end']!r}")
        if train_data_end > train_end:
            raise ValueError(f"config train_data_end {cfg['train_data_end']!r} 超出 "
                             f"数据区间末端 train_end {cfg['train_end']!r}")

    sources = cfg["datasources"]
    if not isinstance(sources, dict):
        raise ValueError("config datasources 必须是对象")
    missing_sources = [k for k in DATASOURCE_KEYS if k not in sources]
    if missing_sources:
        raise ValueError(f"config datasources 缺少逻辑键: {', '.join(missing_sources)}")
    for key in DATASOURCE_KEYS:
        if not isinstance(sources[key], str) or not sources[key].strip():
            raise ValueError(f"config datasources.{key} 必须是非空字符串")


def load_config(path=None):
    """读 config.json 并校验; path 省略时读模块同目录的 config.json。"""
    path = CONFIG_PATH if path is None else path
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        validate_config(cfg)
    except ValueError as exc:
        raise ValueError(f"config {path} 无效: {exc}") from None
    return cfg


def config_hash(cfg):
    """配置快照的 sha256, 规范化为排序键、紧凑分隔的 JSON。"""
    text = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_checkpoint(payload, config, path=""):
    """比对 checkpoint 快照与当前 config, 所有不一致合并进一个 ValueError。"""
    label = path or "<内存>"
    problems = []
    features = payload.get("features")
    if features is None or list(features) != list(config["features"]):
        problems.append(
            f"features 不一致 (checkpoint {len(features or [])} 个, "
            f"config {len(config['features'])} 个)")
    if payload.get("seq_len") != config["seq_len"]:
        problems.append(f"seq_len 不一致 (checkpoint {payload.get('seq_len')}, "
                        f"config {config['seq_len']})")
    section_times = payload.get("section_times")
    if section_times is None or list(section_times) != list(config["section_times"]):
        problems.append(f"section_times 不一致 (checkpoint {section_times}, "
                        f"config {config['section_times']})")
    expected = config_hash(config)
    if payload.get("config_hash") != expected:
        problems.append(f"config_hash 不一致 (checkpoint {payload.get('config_hash')}, "
                        f"config {expected})")
    if problems:
        raise ValueError(f"checkpoint {label} 与 config 不一致: " + "; ".join(problems))


# 模块加载时只读一次; 之后所有入口都以这份或显式传入的 config 为准。
TRAIN_CONFIG = load_config(CONFIG_PATH)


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


# 平台注入值可能是字符串, 也可能是表句柄/命名对象。按顺序尝试这些字段, 最后退回 str()。
_TABLE_NAME_ATTRS = ("table", "table_name", "name", "id", "identifier", "source", "value", "path")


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
    """把平台注入的 datasources 展开成 [(键, 表名), ...]。

    支持 dict-like、表名列表/元组/集合、带 `name` 的对象, 以及值本身是
    `{"name"/"table"/"id"/"table_name": ...}` 的嵌套映射。值不是字符串时
    用 `_table_name` 归一, 不再直接丢弃。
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
        name = _table_name(v)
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
    注入值可以是字符串, 也可以是带 `name`/`table`/`table_name` 等属性的表句柄;
    `_table_name` 统一把它归一成字符串。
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


def section_frame(datasources, start, end, instruments=None, cfg=None):
    """比赛的截面时点表 (date, instrument), 按日期和股票排序去重。

    池表的逻辑键来自 cfg 的 datasources, 平台没注入时才回退到 POOL_TABLE。
    """
    cfg = TRAIN_CONFIG if cfg is None else cfg
    table = resolve_table(datasources, cfg["datasources"]["instruments"]) or POOL_TABLE
    filters = {"date": [start, end]}
    if instruments is not None:
        filters["instrument"] = list(instruments)
    sec = dai.query(f"SELECT date, instrument FROM {table}", filters=filters).df()
    sec["date"] = pd.to_datetime(sec["date"])
    return (sec.drop_duplicates(["date", "instrument"])
               .sort_values(["date", "instrument"])
               .reset_index(drop=True))


# ==== 3. bar 加载 ====

SNAPSHOT_COLS = [
    "pre_close", "open", "high", "low", "close", "deal_number", "volume", "amount",
    "ask_price1", "ask_price2", "ask_price3", "ask_price4", "ask_price5",
    "bid_price1", "bid_price2", "bid_price3", "bid_price4", "bid_price5",
    "ask_volume1", "ask_volume2", "ask_volume3", "ask_volume4", "ask_volume5",
    "bid_volume1", "bid_volume2", "bid_volume3", "bid_volume4", "bid_volume5",
    "ask_num_orders1", "ask_num_orders2", "ask_num_orders3", "ask_num_orders4", "ask_num_orders5",
    "bid_num_orders1", "bid_num_orders2", "bid_num_orders3", "bid_num_orders4", "bid_num_orders5",
]

# 1 分钟全字段表才有的复权因子列; 只用于 pre_close 推导, 聚合后在内部保留, 返回前丢掉。
PRE_CLOSE_FACTOR = "adjust_factor"


def _section_offsets(section_times):
    """截面时刻相对当日零点的纳秒偏移; 时刻来自 config, 不读模块级常量。"""
    return np.array([(int(t[:2]) * 3600 + int(t[3:6]) * 60) * 1_000_000_000
                     for t in section_times], dtype="int64")


def _day_ns(stamps):
    """时间序列的当日零点 (纳秒整数), 与 pandas 的 datetime 精度无关。"""
    return (pd.DatetimeIndex(stamps).normalize()
            .to_numpy().astype("datetime64[ns]").astype("int64"))


def _map_minute_sections(stamps, section_times):
    """分钟时间戳到当日截面的唯一映射, 返回 (day, offs, idx, keep)。

    落在 (t-30min, t] 的 bar 归到截面 t, 即当天不小于 bar 时刻的最早截面; 超过
    最后一个截面时刻的 keep=False。午休时段没有 bar, 09:30 的截面收的是集合竞价
    窗口那根 bar。
    """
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
    """把分钟时间戳映射到当天不小于它的最早截面时刻, 超过最后一个截面时刻的丢弃。"""
    day, offs, idx, keep = _map_minute_sections(stamps, section_times)
    if not keep.any():
        return np.array([], dtype="datetime64[ns]")
    ends = day[keep] + offs[idx[keep]]
    return np.unique(ends.astype("datetime64[ns]"))


class BarSchemaError(ValueError):
    """注入的表不是全字段结构; 这是配置错误, 不能悄悄降级到 1 分钟表。"""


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
    """窗口内没有 pre_close 时用上一交易日收盘乘复权因子补齐, 再退回 open。

    调用方保证 bars 带着 PRE_CLOSE_FACTOR 进来 (1 分钟路径由 _query_bar_rows 校验)。
    """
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
    """把 1 分钟 bar 按截面结束时刻聚合 (窗口 (t-30min, t])。

    PRE_CLOSE_FACTOR 随快照列一起用 last 聚合, 供 _fill_pre_close 使用;
    load_bars 在返回前把它丢掉。
    """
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
    """返回 (bars, source)。优先注入的 30 分钟表; 为空或未注入时由 1 分钟表聚合。

    只接受全字段结构: 查询失败或缺少 instrument / 任一快照列都立刻抛 ValueError,
    并在消息里带上物理表名。1 分钟路径额外要求 PRE_CLOSE_FACTOR 列, 只用于推导
    pre_close, 不会出现在返回值里。没有 28 列适配, 也没有模块级 schema 缓存。
    config 省略时用模块加载的 TRAIN_CONFIG, 1 分钟聚合的截面时刻从它取。
    """
    cfg = TRAIN_CONFIG if cfg is None else cfg
    keys = cfg["datasources"]
    t30 = resolve_table(datasources, keys["bar30m"])
    if t30:
        try:
            bars = _query_bar_rows(t30, start, end, instruments)
        except BarSchemaError:
            # 注入的 30 分钟表结构不对是配置错误, 直接报出表名, 不降级掩盖。
            raise
        except Exception as exc:  # noqa: BLE001
            # 平台可能注入了 30 分钟逻辑名但没有该表权限; 官方 demo 只用 bar1m。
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
    # 复权因子只在内部用于 pre_close 推导; 对外仍只有 date/instrument + 快照列。
    return bars.reset_index(drop=True)[["date", "instrument"] + SNAPSHOT_COLS], "1m"


# ==== 4. 特征 ====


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
    tod = b["date"].dt.hour * 60 + b["date"].dt.minute
    add("todpos", ((tod - 565) / (900 - 565)).clip(0, 1))
    add("isauction", (tod == 565).astype(np.float32))

    # 多日上下文。30 分钟 bar 每天 9 根, 40/80/160 根约等于 5/10/20 日。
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
            # 5 分钟路径特征由 _intraday_features 提供; 这里只放占位列,
            # build_tensor 会按月合并后覆盖。
            out[name] = np.float32(np.nan)
    return out[["date", "instrument"] + names]


_INTRADAY_COLS = (
    ["date", "instrument", "open", "high", "low", "close", "volume", "amount", "deal_number"]
    + ["ask_price1", "bid_price1"]
    + [f"bid_volume{i}" for i in LEVELS] + [f"ask_volume{i}" for i in LEVELS]
)


def _intraday_features(raw, times):
    """5 分钟 bar 聚合成每个 30 分钟 bar 的日内路径特征。

    每根 5 分钟 bar 归到 >= 它的最近 30 分钟时点; 间隔超过 30 分钟
    (午休、隔夜) 的 bar 丢掉。返回 date, instrument 加 _INTRADAY_FEATURES。
    """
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
    """1 分钟 bar 聚合成每个 30 分钟 bar 的微观结构特征。

    映射规则与 _intraday_features 相同: 每根 1 分钟 bar 归到 >= 它的最近 30 分钟
    时点, 间隔超过 30 分钟的丢弃。返回 date, instrument 加 _MICRO1M_FEATURES。
    """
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
    # 1 分钟收盘对上一根 1 分钟收盘 (同票全天连续); 30 分钟边界的跳空归到后一根,
    # 对该 bar 的影响最多一根, 截面标准化后无害。
    raw["ret"] = raw.groupby("instrument", sort=False)["close"].pct_change()
    raw["svol"] = np.sign(raw["ret"].fillna(0.0)) * raw["volume"]
    raw["imp"] = raw["ret"].abs() / (np.sqrt(raw["amount"]) + 1e-9)
    raw["upvol"] = raw["volume"].where(raw["ret"] > 0, 0.0)
    # 每根 30 分钟 bar 内的分钟序号, 用于成交量加权平均时刻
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
    """按月读取 1 分钟 bar 并聚合成 30 分钟微观结构特征。

    平台注入的 bar1m 不存在时返回 None, 占位特征保持 NaN (标准化后按 0 处理)。
    只查 m1 特征用到的列, 把单月查询控制在约七百万行。
    """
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
    """按月读取 5 分钟 bar 并聚合成 30 分钟日内特征。

    平台注入的 bar5m 不存在时返回 None, 让 30 分钟特征照常工作。
    按月分块是为了把单次查询控制在约一百万行。
    """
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
            # 平台只给 30 分钟表权限时, 日内特征整体缺省, 模型仍可推理。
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
        # float16 张量: 统计量按 float32 算再写回, 避免 in-place 混合精度溢出。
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
    """Timestamp -> datetime64[ns], 不受 pandas 内部精度影响。"""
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
            # 平台可能注入 30 分钟逻辑名却没有该表权限; 与 load_bars 一样降级到 bar1m。
            log(f"[warn] 30 分钟表 {t30} 不可用({exc!r}), 改用 1 分钟聚合")
        else:
            stamps = pd.DatetimeIndex(pd.to_datetime(frame["date"])) if len(frame) else []
            if len(stamps):
                return "30m", np.sort(stamps.unique().to_numpy().astype("datetime64[ns]"))
            # 只有表存在但区间内为空时才回退, 这是一条显式的降级路径。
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
    """特征张量 [bar 时点, 股票, 特征] 与截面到时间轴的映射。

    按日历年分块加载 (每块带 buffer_days 回看), 写入一次性分配的内存张量,
    只对当年写入的行做横截面标准化。张量全部在内存里, 也不留模块级状态。
    特征清单、截面时刻和 buffer_days 全部来自 cfg。

    另外返回市场状态矩阵 [bar 时点, 市场特征], 是 market_feature_names 这些
    特征在同一 bar 上的截面均值, 取标准化之前的原始值。MASTER 的门控读它。
    """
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
    # tensor_fp16 把特征张量存成 float16 以减半内存 (延长训练区间时 7GB -> 3.5GB);
    # 截面标准化仍在 float32 副本上算, 写回时截断到 fp16 的精度对 ranking 无影响。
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
        # 第一年不要把查询起点推到数据开始之前: 2019-12 没有分区, dai 会返回空表,
        # 白白走一遍 1 分钟聚合。代价只是 2020 年前 20 日的多日特征为 NaN。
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
            # 截面均值在标准化之前算; 某只票该特征为 NaN 时跳过它, 不影响其他票。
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


def section_style_matrix(X, sec_tidx, cfg):
    """每个截面在窗口末根 bar 上的代理风格矩阵 [S, 股票, len(resid_styles)]。

    特征是截面标准化后的值, 对线性回归等价。无resid_styles 时返回 None。
    """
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
    """逐截面把标签对代理风格做 OLS 残差化, 对齐平台的风格剔除口径。

    有效票少于 min_names 的截面保持原值。返回同形状残差标签。
    """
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


# ==== 5. 模型 ====


class SeqModel(nn.Module):
    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="transformer", n_feat=n_feat, seq_len=seq_len,
                        d_model=d_model, nhead=nhead, nlayers=nlayers,
                        dropout=dropout,
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        # 每只股票先独立编码 8 根 30 分钟 bar; 再让同一个截面里的股票互相 attend,
        # 学习相对强弱和截面结构。cross_layers=0 时与旧模型完全一致。
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, m=None):
        # 训练/推理传进来的布局是 [股票, bar, 特征] 或 [section, 股票, bar, 特征]。
        # m 是市场状态, 只有 arch=master 用; 其余结构为了同一条集成通路接受它。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = self.enc(self.proj(x.reshape(b * n, l, f)) + self.pos)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class PatchTSTModel(nn.Module):
    """PatchTST 的通道混合变体: 沿时间轴切 patch, 每个 patch 线性嵌入成一个 token。

    与 SeqModel 共享 pool/cross_layers/head, 差别只在嵌入粒度: SeqModel 每根 bar
    一个 token, 这里每 patch_len 根 bar 一个 token。不用原作的 channel-independent
    是因为一个 step 有 ksec x 约 999 只股票, 再乘 86 个特征通道显存放不下, 而且
    特征间的交互本身由横截面标准化后的联合编码承载。
    """

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 patch_len=8, patch_stride=8, cross_layers=0, pool="mean"):
        super().__init__()
        patch_len = int(patch_len)
        patch_stride = int(patch_stride)
        n_patch = (int(seq_len) - patch_len) // patch_stride + 1
        self.cfg = dict(arch="patchtst", n_feat=n_feat, seq_len=seq_len,
                        d_model=d_model, nhead=nhead, nlayers=nlayers,
                        dropout=dropout, patch_len=patch_len,
                        patch_stride=patch_stride,
                        cross_layers=int(cross_layers), pool=str(pool))
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.proj = nn.Linear(patch_len * n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, m=None):
        # 布局与 SeqModel 相同: [股票, bar, 特征] 或 [section, 股票, bar, 特征]。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = x.reshape(b * n, l, f)
        # unfold 出 [BN, n_patch, F, patch_len], 转成时间在内侧的 patch 向量。
        h = h.unfold(1, self.patch_len, self.patch_stride).permute(0, 1, 3, 2)
        h = self.proj(h.reshape(h.shape[0], h.shape[1], -1)) + self.pos
        h = self.enc(h)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


def _sinusoidal_pe(seq_len, d_model):
    """MASTER 用的固定正弦位置编码 [seq_len, d_model]。"""
    seq_len, d_model = int(seq_len), int(d_model)
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                    * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
    return pe


class _AttnBlock(nn.Module):
    """MASTER 的一层 attention: pre-LayerNorm 残差, 再接一层 ReLU FFN。

    时间轴和股票轴只差 scale: 官方在股票轴上除以 sqrt(d_model/nhead), 时间轴
    上不除。qkv 之后没有输出投影, 与官方实现一致。
    """

    def __init__(self, d_model, nhead, dropout, scale):
        super().__init__()
        self.nhead = int(nhead)
        self.scale = float(scale)
        self.dropout = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.norm_in = nn.LayerNorm(d_model, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, d_model),
                                 nn.Dropout(dropout))

    def forward(self, x):
        b, l, d = x.shape
        head_dim = d // self.nhead
        q, k, v = self.qkv(self.norm_in(x)).split(d, dim=-1)
        q, k, v = (t.view(b, l, self.nhead, head_dim).transpose(1, 2)
                   for t in (q, k, v))
        # 股票轴上 key 有整个股票池那么多, 用融合 kernel 免掉显式的 [股票, 股票] 矩阵。
        a = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=self.scale,
            dropout_p=self.dropout if self.training else 0.0)
        h = self.norm_ffn(x + a.transpose(1, 2).reshape(b, l, d))
        return h + self.ffn(h)


class MasterModel(nn.Module):
    """MASTER (AAAI 2024): 市场门控 + 票内时序 attention + 同时刻票间 attention。

    与官方实现只差输入布局 (这里多一维 section batch) 和 m 的来源: 官方用指数
    行情造 63 维市场状态, 这里用 MARKET_FEATURES 的截面均值。门控只作用在输入
    特征上, 与官方一致; 三个子模块的先后次序也照官方: 票内 -> 票间 -> 末步聚合。
    """

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 market_feat, gate_beta, cross_layers):
        super().__init__()
        n_feat = int(n_feat)
        market_feat = int(market_feat)
        self.cfg = dict(arch="master", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        market_feat=market_feat, gate_beta=float(gate_beta),
                        cross_layers=int(cross_layers))
        self.gate_beta = float(gate_beta)
        self.gate = nn.Linear(market_feat, n_feat)
        self.proj = nn.Linear(n_feat, d_model)
        self.register_buffer("pe", _sinusoidal_pe(seq_len, d_model))
        self.time_attn = nn.ModuleList(
            _AttnBlock(d_model, nhead, dropout, scale=1.0)
            for _ in range(int(nlayers)))
        self.stock_attn = nn.ModuleList(
            _AttnBlock(d_model, nhead, dropout, scale=(int(d_model) // int(nhead)) ** -0.5)
            for _ in range(int(cross_layers)))
        self.temp_query = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, m=None):
        # 布局 [section, 股票, bar, 特征]; m 是 [section, bar, 市场特征]。
        # 未分批时 x 是 [股票, bar, 特征], m 是 [bar, 市场特征]。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
            if m is not None and m.dim() == 2:
                m = m.unsqueeze(0)
        b, n, l, f = x.shape
        if m is None:
            # 没有市场状态时门控退化成恒等缩放。
            alpha = x.new_ones(b, f)
        else:
            g = torch.nan_to_num(m[:, -1].reshape(b, -1))
            alpha = f * torch.softmax(self.gate(g) / self.gate_beta, dim=-1)
        h = self.proj(x * alpha.view(b, 1, 1, f)) + self.pe[:l]
        h = h.reshape(b * n, l, -1)
        for block in self.time_attn:
            h = block(h)
        # 票间 attention: 同一时刻的股票互为 token, 时间轴并进 batch。
        h = h.reshape(b, n, l, -1).permute(0, 2, 1, 3).reshape(b * l, n, -1)
        for block in self.stock_attn:
            h = block(h)
        h = h.reshape(b, l, n, -1).permute(0, 2, 1, 3)
        # 末步的向量当 query, 对窗口内自己的所有时刻做 attention 聚合。
        q = self.temp_query(h[:, :, -1:, :])
        lam = torch.softmax((h * q).sum(-1), dim=-1)
        out = self.head((lam.unsqueeze(-1) * h).sum(2)).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _CausalConvBlock(nn.Module):
    """因果膨胀卷积块: 左侧补 (k-1)*dilation 个零, 输出长度与输入相同。"""

    def __init__(self, d_model, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d_model, d_model, kernel, dilation=dilation)
        self.norm = nn.GroupNorm(1, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, d_model, seq]
        h = self.conv(torch.nn.functional.pad(x, (self.pad, 0)))
        h = self.drop(torch.nn.functional.gelu(h))
        return self.norm(x + h)


class TcnModel(nn.Module):
    """TCN 编码器: 沿 bar 轴堆 dilation=1,2,4,... 的因果卷积块, 再池化成票向量。

    与 SeqModel 共享 pool/cross_layers/head, 差别只在时序混合靠卷积而非
    attention。nlayers 是卷积块数; L=8 时 3 块 (dilation 1/2/4) 的感受野已覆盖
    整个窗口。nhead 只用于 cross_layers 的票间 attention。
    """

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="tcn", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Conv1d(n_feat, d_model, 1)
        self.blocks = nn.ModuleList(
            _CausalConvBlock(d_model, kernel=3, dilation=2 ** i, dropout=dropout)
            for i in range(int(nlayers)))
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, m=None):
        # 布局与 SeqModel 相同: [股票, bar, 特征] 或 [section, 股票, bar, 特征]。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = x.reshape(b * n, l, f).transpose(1, 2)
        h = self.proj(h)
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class FttModel(nn.Module):
    """FT-Transformer: 末根 bar 的每个特征是一个 token, 显式学特征间交互。

    feature tokenizer 是逐特征的线性映射 (标量 -> d_model 向量), 前缀一个 CLS
    token 做聚合。只用最后一根 bar: 时序上下文已由 r8/ret5d 等 engineered
    特征显式带入, 这个结构的目标是补足 SeqModel 输入投影之外的乘性交互。
    seq_len 只决定推理切片长度, 结构本身不按时间展开。
    """

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="ftt", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.tok_w = nn.Parameter(torch.empty(n_feat, d_model).normal_(std=0.02))
        self.tok_b = nn.Parameter(torch.zeros(n_feat, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.fpos = nn.Parameter(torch.zeros(1, n_feat + 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, int(nlayers))
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, m=None):
        # 布局与 SeqModel 相同; 只取窗口最后一根 bar 做 token 化。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        last = x[:, :, -1, :].reshape(b * n, f)
        h = last.unsqueeze(-1) * self.tok_w + self.tok_b
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.fpos
        h = self.enc(h)[:, 0]
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class ITransformerModel(nn.Module):
    """iTransformer: 每个特征是一个 token, token 内容是该特征在整个窗口上的序列。

    与 FTT 的差别: FTT 的 token 只是末根 bar 的标量, 这里嵌入整条窗口序列,
    attention 在特征间做 (iTransformer 原作的 inverted 维度)。tokens 数 = n_feat,
    激活显存与 FTT 同级, 需要 ksec 4。
    """

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="itransformer", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.proj = nn.Linear(int(seq_len), d_model)
        self.tok_emb = nn.Parameter(torch.zeros(1, n_feat, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout,
                                           batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, int(nlayers))
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, m=None):
        # 布局 [股票, bar, 特征] 或 [section, 股票, bar, 特征]。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = x.reshape(b * n, l, f).transpose(1, 2)
        h = self.proj(h) + self.tok_emb
        h = self.enc(h)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _MixerBlock(nn.Module):
    """TSMixer 的一块: 先沿时间轴 MLP, 再沿特征轴 MLP, 各带 pre-LN 残差。"""

    def __init__(self, seq_len, n_feat, dropout):
        super().__init__()
        self.norm_t = nn.LayerNorm(n_feat)
        self.time_fc = nn.Linear(seq_len, seq_len)
        self.norm_f = nn.LayerNorm(n_feat)
        self.feat_fc = nn.Sequential(nn.Linear(n_feat, n_feat), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(n_feat, n_feat))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, seq, feat]
        h = self.norm_t(x).transpose(1, 2)
        h = self.drop(torch.nn.functional.gelu(self.time_fc(h))).transpose(1, 2)
        x = x + h
        return x + self.feat_fc(self.norm_f(x))


class TSMixerModel(nn.Module):
    """TSMixer: 纯 MLP 的时间-通道交替混合, 无 attention, 显存开销小。"""

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean"):
        super().__init__()
        self.cfg = dict(arch="tsmixer", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead),
                        nlayers=int(nlayers), dropout=float(dropout),
                        cross_layers=int(cross_layers), pool=str(pool))
        self.blocks = nn.ModuleList(
            _MixerBlock(int(seq_len), n_feat, dropout) for _ in range(int(nlayers)))
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
        else:
            self.cross = None
        self.pool = str(pool)
        self.head_in = n_feat
        if self.pool == "attn":
            self.pool_score = nn.Linear(n_feat, 1)
        self.head = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, 1))

    def forward(self, x, m=None):
        # 布局 [股票, bar, 特征] 或 [section, 股票, bar, 特征]。
        # mixer 直接在特征维上工作, 不投影到 d_model; d_model 只留给 cross 层使用。
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = x.reshape(b * n, l, f)
        for block in self.blocks:
            h = block(h)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = h.view(b, n, -1)
        if self.cross is not None:
            h = self.cross(h)
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


class _DualFourierFeatures(nn.Module):
    def __init__(self, num_frequencies, freq_cutoff):
        super().__init__()
        self.freq_cutoff = float(freq_cutoff)
        self.B = nn.Parameter(torch.linspace(0.5, 2.0, int(num_frequencies)))

    def forward(self, t):
        freqs = torch.sigmoid(self.B) * self.freq_cutoff
        angles = 2 * np.pi * t.unsqueeze(-1) * freqs.view(1, 1, -1)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class _ContinuousTimeField(nn.Module):
    def __init__(self, n_feat, num_frequencies, hidden_dim, freq_cutoff):
        super().__init__()
        self.fourier_features = _DualFourierFeatures(num_frequencies, freq_cutoff)
        self.data_encoder = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.time_encoder = nn.Sequential(
            nn.Linear(num_frequencies * 2, hidden_dim), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, n_feat))

    def forward(self, x, t):
        x_fft = torch.fft.rfft(x, dim=1)
        n_freqs = x_fft.shape[1]
        cutoff = max(1, n_freqs // 8)
        mask = torch.zeros(n_freqs, device=x.device, dtype=x_fft.dtype)
        mask[:cutoff] = 1.0
        taper = torch.linspace(1, 0, min(cutoff, n_freqs - cutoff),
                               device=x.device, dtype=x_fft.dtype)
        mask[cutoff:cutoff + len(taper)] = taper
        x_low = torch.fft.irfft(x_fft * mask.view(1, -1, 1), n=x.shape[1], dim=1)
        h_t = self.time_encoder(self.fourier_features(t))
        h_x = self.data_encoder(x_low)
        return self.fusion(torch.cat([h_t, h_x], dim=-1))


class _DiscreteGeometricField(nn.Module):
    def __init__(self, n_feat, num_atoms, hidden_dim):
        super().__init__()
        self.num_atoms = int(num_atoms)
        self.tau = nn.Parameter(torch.linspace(0.05, 0.95, num_atoms))
        self.log_sigma = nn.Parameter(torch.zeros(num_atoms))
        self.omega = nn.Parameter(torch.linspace(10, 100, num_atoms))
        self.phi = nn.Parameter(torch.zeros(num_atoms))
        self.encoder = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.amplitude_head = nn.Linear(hidden_dim, num_atoms * n_feat)
        self.gate_head = nn.Linear(hidden_dim, num_atoms)
        self.residual_net = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, n_feat))

    def forward(self, x, t, sigma_addition):
        h = self.encoder(x).mean(dim=1)
        amplitude = self.amplitude_head(h).view(x.shape[0], self.num_atoms, x.shape[-1])
        gate = torch.sigmoid(self.gate_head(h) * 5).unsqueeze(-1)
        amplitude = amplitude * gate
        te = t.unsqueeze(-1)
        tau = self.tau.view(1, 1, -1)
        sigma = torch.nn.functional.softplus(self.log_sigma).view(1, 1, -1) + 0.02 + sigma_addition
        omega = torch.nn.functional.softplus(self.omega).view(1, 1, -1)
        basis = torch.exp(-((te - tau) ** 2) / (2 * sigma ** 2)) * torch.cos(
            omega * (te - tau) + self.phi.view(1, 1, -1))
        return torch.einsum("btk,bkd->btd", basis, amplitude) + self.residual_net(x)


class DualTimesFieldModel(nn.Module):
    """DualTimesField 双场编码器, 由截面收益目标直接监督。"""

    def __init__(self, n_feat, seq_len, d_model, nhead, nlayers, dropout,
                 cross_layers=0, pool="mean", num_frequencies=16, num_atoms=16,
                 freq_cutoff=10.0, sigma_base=0.05, total_epochs=20):
        super().__init__()
        n_feat = int(n_feat)
        self.cfg = dict(arch="dualtimesfield", n_feat=n_feat, seq_len=int(seq_len),
                        d_model=int(d_model), nhead=int(nhead), nlayers=int(nlayers),
                        dropout=float(dropout), cross_layers=int(cross_layers), pool=str(pool),
                        num_frequencies=int(num_frequencies), num_atoms=int(num_atoms),
                        freq_cutoff=float(freq_cutoff), sigma_base=float(sigma_base),
                        total_epochs=int(total_epochs))
        self.ctf = _ContinuousTimeField(n_feat, int(num_frequencies), int(d_model),
                                        float(freq_cutoff))
        self.dgf = _DiscreteGeometricField(n_feat, int(num_atoms), int(d_model))
        self.sigma_base = float(sigma_base)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(self.total_epochs * 0.3)
        self.register_buffer("current_epoch", torch.zeros((), dtype=torch.float32))
        self.cross_layers = int(cross_layers)
        if self.cross_layers:
            cross_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 2, dropout,
                batch_first=True, activation="gelu")
            self.cross = nn.TransformerEncoder(cross_layer, self.cross_layers)
            self.cross_proj = nn.Linear(n_feat, d_model)
        else:
            self.cross = None
        self.pool = str(pool)
        if self.pool == "attn":
            self.pool_score = nn.Linear(n_feat, 1)
        self.drop = nn.Dropout(float(dropout))
        head_in = int(d_model) if self.cross_layers else n_feat
        self.head = nn.Sequential(nn.LayerNorm(head_in), nn.Linear(head_in, 1))

    def set_epoch(self, epoch):
        self.current_epoch.fill_(float(epoch))

    def forward(self, x, m=None):
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        b, n, l, f = x.shape
        h = x.reshape(b * n, l, f)
        t = torch.linspace(0, 1, l, device=x.device, dtype=x.dtype).expand(b * n, -1)
        ctf = self.ctf(h, t)
        epoch = float(self.current_epoch.item())
        if epoch < self.warmup_epochs:
            eta = 1.0
        else:
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1)
            eta = 0.5 * (1 + math.cos(math.pi * progress))
        h = ctf + self.dgf(h - ctf, t, eta * self.sigma_base)
        if self.pool == "attn":
            w = torch.softmax(self.pool_score(h), dim=1)
            h = (h * w).sum(dim=1)
        else:
            h = h.mean(dim=1)
        h = self.drop(h).view(b, n, -1)
        if self.cross is not None:
            h = self.cross(self.cross_proj(h))
        out = self.head(h).squeeze(-1)
        if squeeze:
            out = out.squeeze(0)
        return out


def build_model(config, n_feat):
    """按 config["arch"] 造时序编码器; 缺省 transformer。几种结构共用一份超参键。"""
    arch = str(config.get("arch", "transformer"))
    base = dict(n_feat=n_feat, seq_len=int(config["seq_len"]),
                d_model=int(config["d_model"]), nhead=int(config["nhead"]),
                nlayers=int(config["nlayers"]), dropout=float(config["dropout"]))
    cross_layers = int(config.get("cross_layers", 0))
    pool = str(config.get("pool", "mean"))
    if arch == "patchtst":
        return PatchTSTModel(patch_len=int(config.get("patch_len", 8)),
                             patch_stride=int(config.get("patch_stride", 8)),
                             cross_layers=cross_layers, pool=pool, **base)
    if arch == "master":
        return MasterModel(market_feat=len(market_feature_names(config["features"])),
                           gate_beta=float(config.get("gate_beta", 2.0)),
                           cross_layers=cross_layers, **base)
    if arch in ("tcn", "ftt"):
        cls = {"tcn": TcnModel, "ftt": FttModel}[arch]
        return cls(cross_layers=cross_layers, pool=pool, **base)
    if arch in ("itransformer", "tsmixer"):
        cls = {"itransformer": ITransformerModel, "tsmixer": TSMixerModel}[arch]
        return cls(cross_layers=cross_layers, pool=pool, **base)
    if arch == "dualtimesfield":
        return DualTimesFieldModel(
            cross_layers=cross_layers, pool=pool,
            num_frequencies=int(config.get("num_frequencies", 16)),
            num_atoms=int(config.get("num_atoms", 16)),
            freq_cutoff=float(config.get("freq_cutoff", 10.0)),
            sigma_base=float(config.get("sigma_base", 0.05)),
            total_epochs=int(config["epochs"]), **base)
    if arch == "transformer":
        return SeqModel(cross_layers=cross_layers, pool=pool, **base)
    raise ValueError(f"未知 arch {arch!r}, 可选 {', '.join(ARCHS)}")


# ==== 6. checkpoint 读写 ====


def _encode_models(models):
    """权重按 float16 base64 存, 控制 JSON 体积。

    平台提交有文件大小限制; 5 个 96 维模型如果按 6 位小数文本存会到 25 MB。
    float16 对推理精度的影响远小于集成本身的方差, 加载时再转回 float32。
    """
    encoded = []
    for m in models:
        sd = {}
        for k, v in m.state_dict().items():
            arr = v.detach().cpu().contiguous().numpy().astype(np.float16)
            sd[k] = {"dtype": "float32",
                     "shape": list(v.shape),
                     "encoding": "base64-fp16",
                     "data": base64.b64encode(arr.tobytes()).decode("ascii")}
        encoded.append({"cfg": m.cfg, "state_dict": sd})
    return encoded


def save_checkpoint(models, path, config, metrics):
    """训练产物: 全部权重 + 训练时那份 config 快照 + 快照的 sha256。"""
    # features/seq_len/section_times 在顶层再存一份, 是为 validate_checkpoint 的显式
    # 对比留的冗余; config 里已经有一份完整快照, 两处必须一致, 不要删顶层副本。
    payload = {
        "features": list(config["features"]),
        "seq_len": int(config["seq_len"]),
        "section_times": list(config["section_times"]),
        "config": config,
        "config_hash": config_hash(config),
        "models": _encode_models(models),
        "metrics": dict(metrics or {}),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return path


def load_checkpoint(path, config):
    """校验 checkpoint 与 config 后重建集成模型; 不兼容旧格式。"""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_checkpoint(payload, config, path)
    models = []
    for item in payload["models"]:
        mcfg = dict(item["cfg"])
        # 旧 checkpoint 的 cfg 没有 arch 键, 一律按基线 transformer 处理。
        arch = mcfg.pop("arch", "transformer")
        if arch == "transformer":
            m = SeqModel(**mcfg)
        elif arch == "patchtst":
            m = PatchTSTModel(**mcfg)
        elif arch == "master":
            m = MasterModel(**mcfg)
        elif arch == "tcn":
            m = TcnModel(**mcfg)
        elif arch == "ftt":
            m = FttModel(**mcfg)
        elif arch == "itransformer":
            m = ITransformerModel(**mcfg)
        elif arch == "tsmixer":
            m = TSMixerModel(**mcfg)
        elif arch == "dualtimesfield":
            m = DualTimesFieldModel(**mcfg)
        else:
            raise ValueError(f"checkpoint {path} 含未知 arch {arch!r}")
        sd = {}
        for k, meta in item["state_dict"].items():
            if meta.get("encoding") == "base64-fp16":
                raw = base64.b64decode(meta["data"])
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                sd[k] = torch.from_numpy(np.ascontiguousarray(arr.reshape(meta["shape"])))
            else:
                t = torch.tensor(meta["data"], dtype=getattr(torch, meta["dtype"]))
                sd[k] = t.reshape(meta["shape"])
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    over = [int(m.cfg["seq_len"]) for m in models
            if int(m.cfg["seq_len"]) > int(config["seq_len"])]
    if over:
        raise ValueError(f"checkpoint {path} 含窗口长度 {over} 超过 config "
                         f"seq_len {config['seq_len']} 的成员; 推理张量按 config "
                         f"seq_len 构建, 装不下更长的窗口")
    overf = [int(m.cfg["n_feat"]) for m in models
             if int(m.cfg["n_feat"]) > len(config["features"])]
    if overf:
        raise ValueError(f"checkpoint {path} 含特征数 {overf} 超过 config "
                         f"features {len(config['features'])} 的成员; 推理按特征前缀切片, "
                         f"装不下更多特征的成员")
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
    IC 是对掩码后的两份排名求相关。方差为 0 的 section 没有定义, 同样跳过。
    IC_IR = 均值 / (总体标准差 + 1e-12), 没有任何有效 section 时返回 (nan, nan)。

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

    accessor(i) 返回第 i 个 section 的 ([L, 股票, 特征], [L, 市场特征]) 两份 float32
    窗口; 第二项可以为 None。本函数不关心数据从哪里来。targets 是
    {"y": [S, 股票], "sections": [S], "train": idx, "val": idx, "train_sub": idx}。

    损失、种子循环、按验证集 IC_IR 保留 best epoch、rank 平均集成都在这里。
    turnover 只记录, 从不参与 epoch 选择。

    返回 (models, metrics), metrics = {"val_ic", "val_ir", "turnover",
    "n_val_sections"}。
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ksec = int(config["ksec"])
    n_feat = len(config["features"])
    wdecay = float(config["weight_decay"])
    feat_drop = float(config.get("feat_drop", 0.0))
    swa_epochs = int(config.get("swa_epochs", 0))
    bag_frac = float(config.get("bag_frac", 1.0))

    y = np.asarray(targets["y"], dtype=np.float32)
    sections = np.asarray(targets["sections"])
    tr = np.asarray(targets["train"], dtype=int)
    va = np.asarray(targets["val"], dtype=int)
    tr_sub = np.asarray(targets["train_sub"], dtype=int)
    Yr = cross_section_ranks(y)
    Yz = cross_section_zscores(y)

    def get(i, train=False):
        window, market = accessor(int(i))
        x = np.ascontiguousarray(window).transpose(1, 0, 2)
        # tensor_fp16 的张量在这里升回 float32; 已是 float32 时 .float() 是零拷贝。
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev).float()
        if train and feat_drop > 0:
            # 训练时随机把一部分特征置零; 特征是截面标准化后的值, 0 就是中性值。
            keep = (torch.rand_like(xt) >= feat_drop).to(xt.dtype)
            xt = xt * keep
        mt = None if market is None else torch.from_numpy(
            np.ascontiguousarray(np.asarray(market, dtype=np.float32))).to(dev)
        r = torch.from_numpy(np.ascontiguousarray(Yr[int(i)])).to(dev)
        z = torch.from_numpy(np.ascontiguousarray(Yz[int(i)])).to(dev)
        return xt, mt, torch.nan_to_num(r), torch.nan_to_num(z), torch.isfinite(r)

    def predict(model, secs):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in secs:
                x, mt, _, _, _ = get(i)
                preds.append(model(x, mt).cpu().numpy())
        return np.stack(preds)

    def report(pred, secs):
        ic, ir = section_rank_ic(pred, y[secs], sections[secs])
        return ic, ir, turnover(pred)

    # smooth_w > 0 时按平滑后的 val IR 选 epoch: 推理端会做同样的平滑,
    # 选模型应与最终目标一致。日志里的 valIR 仍是未平滑口径, 便于和旧实验对齐。
    smooth_w = float(config.get("smooth_w", 0.0))

    def select_ir(pred, secs):
        if smooth_w <= 0.0:
            return report(pred, secs)[1]
        r = cross_section_ranks(pred, min_names=1)
        prev, cur = r[:-1], r[1:]
        both = np.isfinite(prev) & np.isfinite(cur)
        r[1:] = np.where(both, (1.0 - smooth_w) * cur + smooth_w * prev, cur)
        return section_rank_ic(r, y[secs], sections[secs])[1]

    models = []
    for seed in config["seeds"]:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        model = build_model(config, n_feat).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]),
                                weight_decay=wdecay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, int(config["epochs"]) * int(config["steps"]))
        # 每个种子只看训练截面的一个子样本, 让集成成员之间真正去相关。
        if bag_frac < 1.0:
            bag_rng = np.random.default_rng(int(seed) * 1000 + 7)
            n_bag = max(ksec + 1, int(round(len(tr) * bag_frac)))
            tr_seed = np.sort(bag_rng.choice(tr, size=n_bag, replace=False))
        else:
            tr_seed = tr
        tr_sub_seed = (tr_seed[np.linspace(0, len(tr_seed) - 1, 40).astype(int)]
                       if len(tr_seed) > 40 else tr_seed)
        starts = np.arange(len(tr_seed) - ksec)
        # recency_half_life_days: 采样起点按截面日期做指数衰减加权, 近期截面被采更多。
        half_life = float(config.get("recency_half_life_days", 0.0))
        start_p = None
        if half_life > 0.0:
            chunk_dates = pd.to_datetime(sections[tr_seed[:len(tr_seed) - ksec]])
            age_days = (chunk_dates.max() - chunk_dates).days.to_numpy(dtype=np.float64)
            w = 0.5 ** (age_days / half_life)
            start_p = w / w.sum()
        best_ir, best_state = -9.0, None
        swa_states = []
        for ep in range(int(config["epochs"])):
            model.train()
            if hasattr(model, "set_epoch"):
                model.set_epoch(ep)
            rng = np.random.default_rng(int(seed) * 100 + ep)
            pick = rng.choice(starts, size=min(int(config["steps"]), len(starts)),
                              replace=False, p=start_p)
            for st in pick:
                chunk = tr_seed[st:st + ksec]
                xs, mkts, rs, zs, masks = zip(*[get(i, True) for i in chunk])
                xs = torch.stack(xs); rs = torch.stack(rs)
                zs = torch.stack(zs); masks = torch.stack(masks)
                mk = None if mkts[0] is None else torch.stack(mkts)
                pred = model(xs, mk)
                pc = pred - (pred * masks).sum(1, keepdim=True) / masks.sum(1, keepdim=True).clamp(min=1)
                yc = rs - (rs * masks).sum(1, keepdim=True) / masks.sum(1, keepdim=True).clamp(min=1)
                num = (pc * yc * masks).sum(1)
                den = (pc.pow(2) * masks).sum(1).sqrt() * (yc.pow(2) * masks).sum(1).sqrt() + 1e-6
                loss = (1 - num / den).mean() + float(config["w_mse"]) * (
                    ((pred - zs) ** 2 * masks).sum() / masks.sum().clamp(min=1))
                if float(config["w_to"]) > 0 and ksec > 1:
                    scale = pred.std(1, keepdim=True).clamp(min=1e-6)
                    loss = loss + float(config["w_to"]) * (
                        ((pred[1:] - pred[:-1]).abs() * masks[1:] / scale[1:]).sum()
                        / masks[1:].sum().clamp(min=1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            pred_va = predict(model, va)
            ic, ir, to = report(pred_va, va)
            tric, _, _ = report(predict(model, tr_sub_seed), tr_sub_seed)
            ir_sel = select_ir(pred_va, va)
            log(f"seed {seed} epoch {ep + 1} trainIC {tric:.4f} valIC {ic:.4f} "
                f"valIR {ir:.3f} selIR {ir_sel:.3f} turnover {to:.4f}")
            if ir_sel > best_ir:
                best_ir = ir_sel
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if swa_epochs > 0 and ep >= int(config["epochs"]) - swa_epochs:
                swa_states.append({k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()})
        if swa_states:
            # 最后几个 epoch 的权重平均, 比按单点 valIR 选 best epoch 更稳。
            swa = {k: torch.stack([s[k] for s in swa_states]).mean(0)
                   for k in swa_states[0]}
            model.load_state_dict(swa)
            pred_va = predict(model, va)
            ic, ir, to = report(pred_va, va)
            ir_sel = select_ir(pred_va, va)
            log(f"seed {seed} swa valIC {ic:.4f} valIR {ir:.3f} selIR {ir_sel:.3f} "
                f"turnover {to:.4f}")
            if ir_sel > best_ir:
                best_ir = ir_sel
                best_state = swa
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


def train_val_indices(dates, sec_tidx, cfg):
    """训练/验证截面下标: 验证集是 [val_start, val_end], 训练集是其余有效截面。

    给了 train_data_end 时, > val_end 的截面也进训练集 (验证区间不变)。
    drop_section_times 列出的时刻只从训练集剔除 (集合竞价的 09:30 档结构不同)。
    """
    val_start, val_end = cfg["val_start"], cfg["val_end"]
    valid = np.isfinite(sec_tidx) & (sec_tidx >= int(cfg["seq_len"]) - 1)
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    tr_mask = (dates < val_start) | (dates > val_end)
    drop = cfg.get("drop_section_times") or []
    if drop:
        tr_mask &= ~dates.dt.strftime("%H:%M").isin([str(t) for t in drop])
    tr = np.where(valid & tr_mask)[0]
    va = np.where(valid & (dates >= val_start) & (dates <= val_end))[0]
    return tr, va


def train_and_save(datasources, config_path=None, checkpoint_path=None, log=print):
    """读 config、准备数据、调 fit_ensemble、写 checkpoint。训练循环只有一份。

    训练只为复现和合规检查存在: 平台评分加载包里的 checkpoint 后只做推理, 从不调用
    这个入口 (ADR-0005)。改权重请重新跑训练, 不要在推理路径上加训练分支。
    """
    cfg = TRAIN_CONFIG if config_path is None else load_config(config_path)
    checkpoint_path = MODEL_PATH if checkpoint_path is None else checkpoint_path
    sd = cfg["train_start"]
    val_start, val_end = cfg["val_start"], cfg["val_end"]
    # 训练集是 < val_start 的截面, 验证集是 val_start..val_end;
    # 加载到 val_end 即可, train_end 只是数据区间上界, 不必把 2022-2024 全量装进张量。
    # 给了 train_data_end 时把 > val_end 的截面也加进训练集: 验证区间不变,
    # 模型选择不受后段数据污染。
    data_end = str(cfg.get("train_data_end") or val_end)
    insts = sorted(section_frame(datasources, sd, data_end, cfg=cfg)["instrument"]
                   .unique().tolist())
    sec = (section_frame(datasources, sd, data_end, insts, cfg)
           .drop_duplicates("date").reset_index(drop=True))
    X, _times, sec_tidx, MK = build_tensor(datasources, sec, insts, cfg, log=log)
    vwap_table = resolve_table(datasources, cfg["datasources"]["vwap"], required=True)
    lb = dai.query(f"SELECT date, instrument, vwap_return FROM {vwap_table}",
                   filters={"date": [sd, data_end], "instrument": insts}).df()
    Y = make_targets(lb, sec, insts)
    # resid_styles: 标签先对代理风格做截面残差化, 训练目标与平台的风格剔除口径对齐。
    style_mat = section_style_matrix(X, sec_tidx, cfg)
    if style_mat is not None:
        Y = style_residualize(Y, style_mat)
    tr, va = train_val_indices(sec["date"], sec_tidx, cfg)
    log(f"train sections {len(tr)} valid sections {len(va)}")
    tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)] if len(tr) > 40 else tr

    seq_len = int(cfg["seq_len"])

    def accessor(i):
        """第 i 个 section 的 ([L, 股票, 特征], [L, 市场特征]) 窗口。"""
        t = int(sec_tidx[i])
        return (np.ascontiguousarray(X[t - seq_len + 1:t + 1]),
                np.ascontiguousarray(MK[t - seq_len + 1:t + 1]))

    targets = {"y": Y, "sections": sec["date"].to_numpy(),
               "train": tr, "val": va, "train_sub": tr_sub}
    models, metrics = fit_ensemble(accessor, targets, cfg, log=log)

    # checkpoint 带训练时那份完整 config 快照和 sha256, 加载时逐项比对。
    save_checkpoint(models, checkpoint_path, cfg, metrics)
    rss = peak_rss_gib()
    log(f"模型已保存 {checkpoint_path}" + (f", 峰值 RSS {rss:.2f} GiB" if rss == rss
                                            else ", 峰值 RSS 不可用 (非 Linux)"))
    return checkpoint_path


# ==== 9. 推理 ====


def predict_factor(datasources, start_date, end_date, checkpoint_path=MODEL_PATH,
                   config=None, log=print):
    """推理: 返回 ['date','instrument','factor'], 已与比赛股票池对齐。

    checkpoint 加载时校验 features/seq_len/section_times/config_hash; 集成口径
    与训练相同: 每个模型在每个 section 内做百分位 rank, 再对 rank 取平均。
    """
    cfg = TRAIN_CONFIG if config is None else config
    models, _ = load_checkpoint(checkpoint_path, cfg)
    pool = section_frame(datasources, start_date, end_date, cfg=cfg)
    insts = sorted(pool["instrument"].unique().tolist())
    pool = section_frame(datasources, start_date, end_date, insts, cfg)
    sec = pool.drop_duplicates("date").reset_index(drop=True)
    X, _times, sec_tidx, MK = build_tensor(datasources, sec, insts, cfg, log=log)
    # 集成成员的窗口长度可以不同 (如 v3 的 8 根与 patchtst 的 40 根混编);
    # 张量按 config seq_len (成员中的最大值) 构建, 每个成员只切自己那段。
    # 特征数同理: 成员的特征清单必须是 config features 的前缀 (如 84 特征成员
    # 与 92 特征的 m1 成员混编), 按成员 n_feat 切前缀。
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

    # smooth_w > 0 时与上一截面的分数按 (1-w):w 混合, 用少许 IC 换换手。
    # 隔夜那一对也照混 (与 jyc_eval 上测过的 global 变体同口径)。
    smooth_w = float(cfg.get("smooth_w", 0.0))
    if smooth_w > 0.0:
        prev = scores[:-1]
        cur = scores[1:]
        both = np.isfinite(prev) & np.isfinite(cur)
        scores[1:] = np.where(both, (1.0 - smooth_w) * cur + smooth_w * prev, cur)

    # 输出按股票池逐行展开; 张量里的截面只保留每个日期一行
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


def main(datasources, start_date, end_date):
    """加载随包的 MODEL_PATH, 用 TRAIN_CONFIG 校验后只在注入区间上推理, 从不重训。"""
    return predict_factor(datasources, start_date, end_date, MODEL_PATH,
                          config=TRAIN_CONFIG)
