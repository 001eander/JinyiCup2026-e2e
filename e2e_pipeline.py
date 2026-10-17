"""过渡入口: 训练驱动与推理打分。

模型、checkpoint 读写、指标和训练循环都在 submission_main; 这里只做配置读取、
数据准备和 checkpoint 落盘, 不再包含任何训练循环、损失代码或超参默认值。
ticket 8 会删除本模块并把 predict_factor 搬进 submission_main。

提交约束
--------
- `main(datasources, start_date, end_date)` 只做推理, 权重来自随包提交的 JSON。
- 私榜阶段平台用 `train_and_save(datasources)` 在隔离环境从零重训, 因此这里所有
  随机性都由 config 里的种子固定, 训练不依赖外部网络或本地中间文件。
- 只使用计算时点及此前可获得的信息; 训练/验证的时间区间互不重叠。
"""

import dai
import numpy as np
import pandas as pd
import torch

from submission_main import (
    MODEL_PATH, TRAIN_CONFIG, build_tensor, fit_ensemble, load_checkpoint,
    load_config, make_targets, peak_rss_gib, rank_average, resolve_table,
    save_checkpoint, section_frame,
)


def train_and_save(datasources, config_path=None, checkpoint_path=None, log=print):
    """读 config、准备数据、调 fit_ensemble、写 checkpoint。训练循环只有一份。"""
    cfg = TRAIN_CONFIG if config_path is None else load_config(config_path)
    checkpoint_path = MODEL_PATH if checkpoint_path is None else checkpoint_path
    sd, ed = cfg["train_start"], cfg["train_end"]
    val_start, val_end = cfg["val_start"], cfg["val_end"]
    data_end = max(pd.Timestamp(ed), pd.Timestamp(val_end)).strftime("%Y-%m-%d %H:%M:%S")
    insts = sorted(section_frame(datasources, sd, data_end)["instrument"].unique().tolist())
    sec = (section_frame(datasources, sd, data_end, insts)
           .drop_duplicates("date").reset_index(drop=True))
    X, _times, sec_tidx = build_tensor(datasources, sec, insts, cfg, log=log)
    vwap_table = resolve_table(datasources, cfg["datasources"]["vwap"], required=True)
    lb = dai.query(f"SELECT date, instrument, vwap_return FROM {vwap_table}",
                   filters={"date": [sd, data_end], "instrument": insts}).df()
    Y = make_targets(lb, sec, insts)
    valid = np.isfinite(sec_tidx) & (sec_tidx >= cfg["seq_len"] - 1)
    tr = np.where(valid & (sec["date"] < val_start))[0]
    va = np.where(valid & (sec["date"] >= val_start) & (sec["date"] <= val_end))[0]
    log(f"train sections {len(tr)} valid sections {len(va)}")
    tr_sub = tr[np.linspace(0, len(tr) - 1, 40).astype(int)] if len(tr) > 40 else tr

    seq_len = int(cfg["seq_len"])

    def accessor(i):
        """第 i 个 section 的 [L, 股票, 特征] 窗口; fit_ensemble 不关心数据来源。"""
        t = int(sec_tidx[i])
        return np.ascontiguousarray(X[t - seq_len + 1:t + 1])

    targets = {"y": Y, "sections": sec["date"].to_numpy(),
               "train": tr, "val": va, "train_sub": tr_sub}
    models, metrics = fit_ensemble(accessor, targets, cfg, log=log)

    # checkpoint 带训练时那份完整 config 快照和 sha256, 加载时逐项比对。
    save_checkpoint(models, checkpoint_path, cfg, metrics)
    rss = peak_rss_gib()
    log(f"模型已保存 {checkpoint_path}" + (f", 峰值 RSS {rss:.2f} GiB" if rss == rss
                                            else ", 峰值 RSS 不可用 (非 Linux)"))
    return checkpoint_path


def predict_factor(datasources, start_date, end_date, checkpoint_path=MODEL_PATH,
                   config=None, log=print):
    """推理: 返回 ['date','instrument','factor'], 已与比赛股票池对齐。

    checkpoint 加载时校验 features/seq_len/section_times/config_hash; 集成口径
    与训练相同: 每个模型在每个 section 内做百分位 rank, 再对 rank 取平均。
    """
    cfg = TRAIN_CONFIG if config is None else config
    models, payload = load_checkpoint(checkpoint_path, cfg)
    pool = section_frame(datasources, start_date, end_date)
    insts = sorted(pool["instrument"].unique().tolist())
    pool = section_frame(datasources, start_date, end_date, insts)
    sec = pool.drop_duplicates("date").reset_index(drop=True)
    X, _times, sec_tidx = build_tensor(datasources, sec, insts, cfg, log=log)
    L = int(payload["seq_len"])
    dates = pd.to_datetime(sec["date"])
    uniq = pd.Index(dates.unique())
    sec_bar = sec_tidx
    valid = np.isfinite(sec_bar) & (sec_bar >= L - 1)
    log(f"推理 sections={len(uniq)} valid={int(valid.sum())}")
    scores = np.full((len(uniq), len(insts)), np.nan, dtype=np.float64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models:
        m.to(dev).eval()
    for k in np.where(valid)[0]:
        t = int(sec_bar[k])
        x = np.ascontiguousarray(X[t - L + 1:t + 1].transpose(1, 0, 2))
        xt = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            preds = [m(xt).cpu().numpy().reshape(1, -1) for m in models]
        scores[k] = rank_average(preds)[0]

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
