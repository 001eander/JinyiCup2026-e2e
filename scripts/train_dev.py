"""本地开发: 训练 checkpoint, 再在验证区间推理并写出因子 CSV。

只用于开发容器, 不随提交包上传。数据源在这里写死是为了让开发容器能直接跑;
提交包内的数据源始终由平台注入的 `datasources` 提供。

用法:
  python scripts/train_dev.py --train-end "2021-12-31 23:59:59" \
      --val-start 2022-01-01 --val-end 2022-03-01
ticket 7 会把这里的区间参数换成 --config / --checkpoint。
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# 开发容器里的全字段表 (与平台注入的评测表结构一致, 物理名不同)
DEV_DATASOURCES = {
    "bar30m": "cpt_jyc_2026_stock_bar30m",
    "bar1m": "cpt_jyc_2026_stock_bar1m",
    "instruments": "cpt_jyc_2026_instruments",
    "vwap": "cpt_jyc_2026_vwap",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="开发用训练 + 验证区间因子输出")
    parser.add_argument("--train-end", default=None, help="覆盖训练结束时间")
    parser.add_argument("--val-start", default="2022-01-01")
    parser.add_argument("--val-end", default="2022-03-01")
    parser.add_argument("--factor-csv", default=os.path.join(REPO, "artifacts", "factor_val.csv"))
    args = parser.parse_args(argv)

    import submission_main as sm

    hp = {}
    if args.train_end:
        hp["train_end"] = args.train_end
    # 权重写到 submission_main.MODEL_PATH, 后面的 main() 直接读同一个文件
    sm.train_and_save(DEV_DATASOURCES, hp=hp or None,
                      val_start=args.val_start, val_end=args.val_end)

    factor = sm.main(DEV_DATASOURCES, args.val_start, args.val_end)
    out_dir = os.path.dirname(os.path.abspath(args.factor_csv))
    os.makedirs(out_dir, exist_ok=True)
    factor.to_csv(args.factor_csv, index=False)
    n_sections = factor["date"].nunique()
    print(f"factor -> {args.factor_csv} rows={len(factor)} sections={n_sections}")
    return factor


if __name__ == "__main__":
    main()
