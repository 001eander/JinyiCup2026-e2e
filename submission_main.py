"""提交薄入口。

平台加载随包提交的 checkpoint 后只做推理, 从不重训 (ADR-0005)。
训练入口 `train_and_save` 只为复现和合规检查存在, 不参与评分。
实现位于 `jinyicup` 源码包; 这里只重导出平台要求的四个公开名称。
"""

from jinyicup import MODEL_PATH, TRAIN_CONFIG, main, train_and_save

__all__ = ["main", "train_and_save", "MODEL_PATH", "TRAIN_CONFIG"]
