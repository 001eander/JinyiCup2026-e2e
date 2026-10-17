"""提交入口。

平台会 import 本模块的 `main` 函数并传入 datasources / start_date / end_date,
返回 ['date','instrument','factor'] 三列; 私榜阶段平台调用 `train_and_save`
在隔离环境从零重训。两者都只依赖 e2e_pipeline 的公共实现。

datasources 是运行期唯一的数据来源: 所有行情/标签表名都从注入的映射里解析,
代码不会回退到正式环境的表名 (否则验证集环境会因为无权限而报错)。
"""

from e2e_model import FEATS, SEQ_LEN
from e2e_pipeline import MODEL_PATH, HP, predict_factor, train_and_save

__all__ = ["main", "train_and_save", "MODEL_PATH", "HP", "FEATS", "SEQ_LEN"]


def main(datasources, start_date, end_date):
    """加载提交的权重, 在注入的区间上推理出因子。"""
    return predict_factor(datasources, start_date, end_date, MODEL_PATH)


if __name__ == "__main__":
    import os

    from bigmodule import M

    # 本地冒烟: 通过环境变量提供表名, 例如
    #   JYC_BAR1M_TABLE=... JYC_INSTRUMENTS_TABLE=... python submission_main.py
    datasources = {
        key: os.environ[f"JYC_{key.upper()}_TABLE"]
        for key in ("bar30m", "bar1m", "instruments", "vwap")
        if os.environ.get(f"JYC_{key.upper()}_TABLE")
    }
    factor_data = main(datasources, "2022-01-01 00:00:00", "2022-03-01 23:59:59")
    print(factor_data.head())
    M.jyc_eval._latest(factor_data=factor_data, show=True)
