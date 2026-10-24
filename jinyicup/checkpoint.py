"""模型集成的 JSON checkpoint 读写。"""

import base64
import json

import numpy as np
import torch

from .config import config_hash, validate_checkpoint
from .models import ARCH_REGISTRY


def _encode_models(models):
    """权重按 float16 base64 存, 控制 JSON 体积。"""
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
    """校验 checkpoint 与 config 后按架构注册表重建集成模型。"""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_checkpoint(payload, config, path)
    models = []
    for item in payload["models"]:
        mcfg = dict(item["cfg"])
        arch = mcfg.pop("arch", "transformer")
        if arch not in ARCH_REGISTRY:
            raise ValueError(f"checkpoint {path} 含未知 arch {arch!r}")
        m = ARCH_REGISTRY[arch](**mcfg)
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
