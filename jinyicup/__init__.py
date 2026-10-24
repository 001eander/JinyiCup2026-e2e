"""进益资本杯训练与推理源码包。"""

from .api import main
from .bars import BarSchemaError, SNAPSHOT_COLS, load_bars
from .checkpoint import load_checkpoint, save_checkpoint
from .config import (CONFIG_PATH, MODEL_PATH, TRAIN_CONFIG, config_hash,
                     load_config, validate_checkpoint, validate_config)
from .datasources import resolve_table, section_frame
from .features import (FEATURE_NAMES, _bar_source, build_features, build_tensor,
                       feature_names, market_feature_names)
from .inference import predict_factor
from .metrics import (cross_section_ranks, cross_section_zscores, rank_average,
                      section_rank_ic, smooth_scores, turnover)
from .models import (ARCH_REGISTRY, ARCHS, DualTimesFieldModel, FttModel,
                     ITransformerModel, MasterModel, PatchTSTModel, SeqModel,
                     TcnModel, TSMixerModel, build_model)
from .targets import make_targets, section_style_matrix, style_residualize
from .training import fit_ensemble, peak_rss_gib, train_and_save, train_val_indices

__all__ = [
    "ARCH_REGISTRY", "ARCHS", "BarSchemaError", "CONFIG_PATH",
    "DualTimesFieldModel", "FEATURE_NAMES", "FttModel", "ITransformerModel",
    "MODEL_PATH", "MasterModel", "PatchTSTModel", "SNAPSHOT_COLS", "SeqModel",
    "TRAIN_CONFIG", "TcnModel", "TSMixerModel", "build_features", "build_model",
    "build_tensor", "config_hash", "cross_section_ranks", "cross_section_zscores",
    "feature_names", "fit_ensemble", "load_bars", "load_checkpoint", "load_config",
    "main", "make_targets", "market_feature_names", "peak_rss_gib", "predict_factor",
    "rank_average", "resolve_table", "save_checkpoint", "section_frame",
    "section_rank_ic", "section_style_matrix", "smooth_scores", "style_residualize",
    "train_and_save", "train_val_indices", "turnover", "validate_checkpoint",
    "validate_config",
]
