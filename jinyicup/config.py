"""配置加载、规范哈希与 checkpoint 配置一致性校验。"""

import hashlib
import json
import os
from datetime import datetime

from .models import ARCHS

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(MODULE_DIR, "config.json")
MODEL_PATH = os.path.join(MODULE_DIR, "transformer_model.json")

REQUIRED_KEYS = (
    "seq_len", "d_model", "nhead", "nlayers", "dropout", "weight_decay",
    "w_mse", "w_to", "epochs", "steps", "ksec", "lr", "seeds",
    "train_start", "train_end", "val_start", "val_end", "buffer_days",
    "section_times", "features", "datasources",
    "cross_layers", "pool", "feat_drop", "swa_epochs",
)

DATASOURCE_KEYS = ("bar30m", "bar1m", "instruments", "vwap")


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
        from .features import market_feature_names

        if not market_feature_names(cfg["features"]):
            from .features import MARKET_FEATURES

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
    from .features import FEATURE_NAMES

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
    """读 config.json 并校验; path 省略时读提交根目录的 config.json。"""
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


TRAIN_CONFIG = load_config(CONFIG_PATH)
