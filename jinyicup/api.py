"""比赛评分入口。"""

from .config import MODEL_PATH, TRAIN_CONFIG
from .inference import predict_factor


def main(datasources, start_date, end_date):
    """加载随包的 MODEL_PATH, 用 TRAIN_CONFIG 校验后只在注入区间上推理, 从不重训。"""
    return predict_factor(datasources, start_date, end_date, MODEL_PATH,
                          config=TRAIN_CONFIG)
