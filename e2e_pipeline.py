"""过渡入口: 训练与推理打分。

数据路径 (数据源解析 / bar 加载 / 特征张量 / 目标) 已迁到 submission_main, 这里只
保留训练循环和推理打分; ticket 8 会把这些搬进 submission_main 并删除本模块。

提交约束
--------
- `main(datasources, start_date, end_date)` 只做推理, 权重来自随包提交的 JSON。
- 私榜阶段平台用 `train_and_save(datasources)` 在隔离环境从零重训, 因此这里所有
  随机性都由种子固定, 训练不依赖外部网络或本地中间文件。
- 只使用计算时点及此前可获得的信息; 训练/验证的时间区间互不重叠。
"""

import os

import dai
import numpy as np
import pandas as pd
import torch

from e2e_model import SeqModel, load_weights, save_weights
from submission_main import (
    FEATS, SECTION_TIMES, build_tensor, cross_section_ranks, cross_section_zscores,
    make_targets, peak_rss_gib, resolve_table, section_frame, section_rank_ic, turnover,
)

HP = dict(seq_len=8, d_model=64, nhead=4, nlayers=2, dropout=0.2, w_mse=1.0,
          w_to=0.3, epochs=8, steps=400, ksec=8, lr=1e-3, seeds=(0, 1, 2),
          train_start="2020-01-01 00:00:00", train_end="2024-12-31 23:59:59",
          buffer_days=20, section_times=list(SECTION_TIMES), features=list(FEATS))

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transformer_model.json")


def train_and_save(datasources, model_path=None, hp=None, val_start="2022-01-01",
                   val_end="2022-03-01", log=print):
    """在训练区间上从零训练并保存 JSON 权重。"""
    cfg = dict(HP)
    cfg.update(hp or {})
    model_path = model_path or MODEL_PATH
    sd, ed = cfg["train_start"], cfg["train_end"]
    data_end = cfg.get("data_end") or max(pd.Timestamp(ed), pd.Timestamp(val_end)).strftime("%Y-%m-%d %H:%M:%S")
    insts = sorted(section_frame(datasources, sd, data_end)["instrument"].unique().tolist())
    sec = (section_frame(datasources, sd, data_end, insts)
           .drop_duplicates("date").reset_index(drop=True))
    X, _times, sec_tidx = build_tensor(datasources, sec, insts, cfg, log=log)
    vwap_table = resolve_table(datasources, "vwap", required=True)
    lb = dai.query(f"SELECT date, instrument, vwap_return FROM {vwap_table}",
                   filters={"date": [sd, data_end], "instrument": insts}).df()
    Y = make_targets(lb, sec, insts)
    Yr = cross_section_ranks(Y)
    Yz = cross_section_zscores(Y)
    valid = np.isfinite(sec_tidx) & (sec_tidx >= cfg["seq_len"] - 1)
    tr = np.where(valid & (sec["date"] < val_start))[0]
    va = np.where(valid & (sec["date"] >= val_start) & (sec["date"] <= val_end))[0]
    log(f"train sections {len(tr)} valid sections {len(va)}")
    tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)] if len(tr) > 40 else tr

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get(i):
        t = int(sec_tidx[i])
        x = np.ascontiguousarray(X[t - cfg["seq_len"] + 1:t + 1].transpose(1, 0, 2))
        return (torch.from_numpy(x).to(dev), torch.nan_to_num(torch.from_numpy(Yr[i]).to(dev)),
                torch.nan_to_num(torch.from_numpy(Yz[i]).to(dev)), torch.isfinite(torch.from_numpy(Yr[i]).to(dev)))

    def evaluate(model, secs):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in secs:
                x, _, _, _ = get(i)
                preds.append(model(x).cpu().numpy())
        P = np.stack(preds)
        secs = np.asarray(secs)
        ic, ir = section_rank_ic(P, Y[secs], sec["date"].to_numpy()[secs])
        return ic, ir, turnover(P)

    models = []
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SeqModel(seq_len=cfg["seq_len"], d_model=cfg["d_model"], nhead=cfg["nhead"],
                         nlayers=cfg["nlayers"], dropout=cfg["dropout"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * cfg["steps"])
        starts = np.arange(len(tr) - cfg["ksec"])
        best = (-9, None, float("nan"))
        for ep in range(cfg["epochs"]):
            model.train()
            rng = np.random.default_rng(seed * 100 + ep)
            pick = rng.choice(starts, size=min(cfg["steps"], len(starts)), replace=False)
            for st in pick:
                chunk = tr[st:st + cfg["ksec"]]
                xs, rs, zs, ms = zip(*[get(i) for i in chunk])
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
            ic, ir, to = evaluate(model, va)
            tric, _, _ = evaluate(model, tr_sub)
            log(f"seed {seed} epoch {ep + 1} trainIC {tric:.4f} valIC {ic:.4f} "
                f"valIR {ir:.3f} turnover {to:.4f}")
            if ir > best[0]:
                best = (ir, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, to)
        model.load_state_dict(best[1])
        models.append(model)
    # source 由 build_tensor 只记日志; 写进 checkpoint 是 ticket 7 的事。
    save_weights(models, model_path, extra={"hp": {k: (list(v) if isinstance(v, tuple) else v)
                                                   for k, v in cfg.items()},
                                            "val_ic_ir": best[0],
                                            "val_turnover": best[2]})
    rss = peak_rss_gib()
    log(f"模型已保存 {model_path}" + (f", 峰值 RSS {rss:.2f} GiB" if rss == rss
                                       else ", 峰值 RSS 不可用 (非 Linux)"))
    return model_path


def predict_factor(datasources, start_date, end_date, model_path, hp=None, log=print):
    """推理: 返回 ['date','instrument','factor'], 已与比赛股票池对齐。"""
    cfg = dict(HP)
    cfg.update(hp or {})
    pool = section_frame(datasources, start_date, end_date)
    insts = sorted(pool["instrument"].unique().tolist())
    pool = section_frame(datasources, start_date, end_date, insts)
    sec = pool.drop_duplicates("date").reset_index(drop=True)
    X, _times, sec_tidx = build_tensor(datasources, sec, insts, cfg, log=log)
    models, payload = load_weights(model_path)
    L = payload.get("seq_len", cfg["seq_len"])
    dates = pd.to_datetime(sec["date"])
    uniq = pd.Index(dates.unique())
    sec_bar = sec_tidx
    valid = np.isfinite(sec_bar) & (sec_bar >= L - 1)
    log(f"推理 sections={len(uniq)} valid={int(valid.sum())}")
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
