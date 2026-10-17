"""训练入口 (私榜阶段平台调用 train_and_save)。

与预测端共用 e2e_pipeline 的同一份实现: 特征、模型、损失、随机种子都在那里定义,
超参和特征清单来自 config.json, 保证公榜提交的权重与私榜从零重训的结果一致。
"""

from e2e_pipeline import MODEL_PATH, predict_factor, train_and_save

__all__ = ["train_and_save", "predict_factor", "MODEL_PATH"]
