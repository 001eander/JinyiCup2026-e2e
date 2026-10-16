"""提交入口。

平台会 import 本模块的 `main` 函数并传入 datasources / start_date / end_date,
返回 ['date','instrument','factor'] 三列; 私榜阶段平台调用 `train_and_save`
在隔离环境从零重训。两者都只依赖 e2e_pipeline 的公共实现。
"""

from e2e_model import FEATS, SEQ_LEN
from e2e_pipeline import MODEL_PATH, HP, predict_factor, train_and_save

__all__ = ["main", "train_and_save", "MODEL_PATH", "HP", "FEATS", "SEQ_LEN"]


def main(datasources, start_date, end_date):
    """加载提交的权重, 在注入的区间上推理出因子。"""
    return predict_factor(datasources, start_date, end_date, MODEL_PATH)


if __name__ == "__main__":
    from bigmodule import M

    datasources = {
        "bar30m": "cpt_jyc_2026_stock_bar30m",
        "bar1m": "cpt_jyc_2026_stock_bar1m",
        "instruments": "cpt_jyc_2026_instruments",
        "vwap": "cpt_jyc_2026_vwap",
    }
    factor_data = main(datasources, "2022-01-01 00:00:00", "2022-03-01 23:59:59")
    print(factor_data.head())
    M.jyc_eval._latest(factor_data=factor_data, show=True)
