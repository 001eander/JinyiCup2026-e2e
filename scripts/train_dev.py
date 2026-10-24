"""唯一的开发脚本: 按 config 训练 checkpoint, 再在验证区间推理并写出因子 CSV。

只在开发容器里跑, 不随提交包上传。数据源在这里写死是为了让开发容器能直接跑;
提交包内的数据源始终由平台注入的 `datasources`。平台评分加载 checkpoint 后只推理,
从不调用这里的训练入口 (ADR-0005)。

超参只来自 config.json (或用 --config 指向的另一份), 这里没有任何超参开关。
--config 必须与 checkpoint 的 config 快照一致, 否则 main / predict_factor 会拒绝加载。

用法:
  python scripts/train_dev.py
  python scripts/train_dev.py --config config.dev.json \
      --checkpoint artifacts/dev_model.json \
      --val-start 2022-01-01 --val-end 2022-03-01
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# 开发容器里的全字段表 (与平台注入的评测表结构一致, 物理名不同)
DEV_DATASOURCES = {
    "bar30m": "cpt_jyc_2026_stock_bar30m",
    "bar5m": "cpt_jyc_2026_stock_bar5m",
    "bar1m": "cpt_jyc_2026_stock_bar1m",
    "instruments": "cpt_jyc_2026_instruments",
    "vwap": "cpt_jyc_2026_vwap",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="开发用训练 + 验证区间因子输出")
    parser.add_argument("--config", default=None,
                        help="config.json 路径; 省略时用提交根目录的 config.json")
    parser.add_argument("--checkpoint", default=None,
                        help="checkpoint 路径; 省略时写 jinyicup.MODEL_PATH")
    parser.add_argument("--factor-csv", default=os.path.join(REPO, "artifacts", "factor_val.csv"))
    parser.add_argument("--val-start", default=None, help="覆盖 config 的 val_start")
    parser.add_argument("--val-end", default=None, help="覆盖 config 的 val_end")
    parser.add_argument("--metrics-json", default=None,
                        help="可选: 写出本次训练与因子输出的元数据 JSON")
    args = parser.parse_args(argv)

    import jinyicup as sm

    cfg = sm.TRAIN_CONFIG if args.config is None else sm.load_config(args.config)
    val_start = args.val_start or cfg["val_start"]
    val_end = args.val_end or cfg["val_end"]
    checkpoint = args.checkpoint or sm.MODEL_PATH

    sm.train_and_save(DEV_DATASOURCES, config_path=args.config,
                      checkpoint_path=checkpoint)

    factor = sm.predict_factor(DEV_DATASOURCES, val_start, val_end,
                               checkpoint_path=checkpoint, config=cfg)
    out_dir = os.path.dirname(os.path.abspath(args.factor_csv))
    os.makedirs(out_dir, exist_ok=True)
    factor.to_csv(args.factor_csv, index=False)
    n_sections = factor["date"].nunique()
    print(f"factor -> {args.factor_csv} rows={len(factor)} sections={n_sections}")
    if args.metrics_json:
        _, payload = sm.load_checkpoint(checkpoint, cfg)
        config_path = args.config or sm.CONFIG_PATH
        report = {
            "config_path": os.path.abspath(config_path),
            "config_hash": sm.config_hash(cfg),
            "checkpoint": os.path.abspath(checkpoint),
            "factor_csv": os.path.abspath(args.factor_csv),
            "val_start": val_start,
            "val_end": val_end,
            "checkpoint_metrics": payload.get("metrics", {}),
            "rows": len(factor),
            "sections": n_sections,
        }
        metrics_dir = os.path.dirname(os.path.abspath(args.metrics_json))
        os.makedirs(metrics_dir, exist_ok=True)
        with open(args.metrics_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    return factor


if __name__ == "__main__":
    main()
