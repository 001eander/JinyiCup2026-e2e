"""集成训练、训练/验证切分与 checkpoint 训练入口。"""

import sys

import dai
import numpy as np
import pandas as pd
import torch

from .checkpoint import save_checkpoint
from .config import MODEL_PATH, TRAIN_CONFIG, load_config
from .datasources import resolve_table, section_frame
from .features import build_tensor
from .metrics import (cross_section_ranks, cross_section_zscores, rank_average,
                      section_rank_ic, smooth_scores, turnover)
from .models import build_model
from .targets import make_targets, section_style_matrix, style_residualize


def peak_rss_gib():
    """进程峰值 RSS (GiB); Linux 以外无法取到同一口径时返回 nan。"""
    try:
        import resource
    except ImportError:
        return float("nan")
    if not sys.platform.startswith("linux"):
        return float("nan")
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 ** 2)


def fit_ensemble(accessor, targets, config, log=print):
    """训练集成模型的唯一实现。"""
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
    Yr = cross_section_ranks(y)
    Yz = cross_section_zscores(y)

    def get(i, train=False):
        window, market = accessor(int(i))
        x = np.ascontiguousarray(window).transpose(1, 0, 2)
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev).float()
        if train and feat_drop > 0:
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

    smooth_w = float(config.get("smooth_w", 0.0))

    def select_ir(pred, secs):
        if smooth_w <= 0.0:
            return report(pred, secs)[1]
        r = smooth_scores(cross_section_ranks(pred, min_names=1), smooth_w)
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
        if bag_frac < 1.0:
            bag_rng = np.random.default_rng(int(seed) * 1000 + 7)
            n_bag = max(ksec + 1, int(round(len(tr) * bag_frac)))
            tr_seed = np.sort(bag_rng.choice(tr, size=n_bag, replace=False))
        else:
            tr_seed = tr
        tr_sub_seed = (tr_seed[np.linspace(0, len(tr_seed) - 1, 40).astype(int)]
                       if len(tr_seed) > 40 else tr_seed)
        starts = np.arange(len(tr_seed) - ksec)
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
    """训练/验证截面下标: 验证集是 [val_start, val_end], 训练集是其余有效截面。"""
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
    val_end = cfg["val_end"]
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
    style_mat = section_style_matrix(X, sec_tidx, cfg)
    if style_mat is not None:
        Y = style_residualize(Y, style_mat)
    tr, va = train_val_indices(sec["date"], sec_tidx, cfg)
    log(f"train sections {len(tr)} valid sections {len(va)}")
    tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)] if len(tr) > 40 else tr

    seq_len = int(cfg["seq_len"])

    def accessor(i):
        t = int(sec_tidx[i])
        return (np.ascontiguousarray(X[t - seq_len + 1:t + 1]),
                np.ascontiguousarray(MK[t - seq_len + 1:t + 1]))

    targets = {"y": Y, "sections": sec["date"].to_numpy(),
               "train": tr, "val": va, "train_sub": tr_sub}
    models, metrics = fit_ensemble(accessor, targets, cfg, log=log)

    save_checkpoint(models, checkpoint_path, cfg, metrics)
    rss = peak_rss_gib()
    log(f"模型已保存 {checkpoint_path}" + (f", 峰值 RSS {rss:.2f} GiB" if rss == rss
                                            else ", 峰值 RSS 不可用 (非 Linux)"))
    return checkpoint_path
