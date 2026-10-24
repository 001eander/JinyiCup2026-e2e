"""checkpoint 一致性: 训练时的配置快照必须与加载时的 config 对得上。

全是纯 dict 用例, 不依赖 numpy/pandas/torch/dai; 桩只用于导入 submission_main。
运行: python -m unittest discover -s tests -v
"""

import copy
import json
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入被测模块)

from jinyicup import config as sm  # noqa: E402
from jinyicup.features import feature_names  # noqa: E402

CHECKPOINT = "artifacts/transformer_model.json"


def _payload(cfg):
    return {"features": list(cfg["features"]),
            "seq_len": int(cfg["seq_len"]),
            "section_times": list(cfg["section_times"]),
            "config": copy.deepcopy(cfg),
            "config_hash": sm.config_hash(cfg),
            "models": [],
            "metrics": {}}


class ConfigFileTest(unittest.TestCase):
    def test_shipped_config_loads_and_features_are_known(self):
        cfg = sm.load_config(os.path.join(REPO, "config.json"))
        self.assertEqual(cfg["features"], sm.TRAIN_CONFIG["features"])
        # 特征清单是 feature_names 的子集即可; 全量覆盖的写法在新特征加入后会误伤。
        self.assertTrue(set(cfg["features"]) <= set(feature_names()))
        self.assertEqual(cfg["section_times"], sm.TRAIN_CONFIG["section_times"])

    def test_config_hash_is_canonical(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        reordered = {k: cfg[k] for k in reversed(list(cfg))}
        self.assertEqual(sm.config_hash(cfg), sm.config_hash(reordered))
        changed = copy.deepcopy(cfg)
        changed["seq_len"] += 1
        self.assertNotEqual(sm.config_hash(cfg), sm.config_hash(changed))


class ValidateCheckpointTest(unittest.TestCase):
    def test_matching_payload_passes(self):
        sm.validate_checkpoint(_payload(sm.TRAIN_CONFIG), sm.TRAIN_CONFIG, CHECKPOINT)

    def test_feature_mismatch_names_feature_and_path(self):
        payload = _payload(sm.TRAIN_CONFIG)
        payload["features"] = payload["features"][:-1]
        with self.assertRaises(ValueError) as ctx:
            sm.validate_checkpoint(payload, sm.TRAIN_CONFIG, CHECKPOINT)
        message = str(ctx.exception)
        self.assertIn("features", message)
        self.assertIn(CHECKPOINT, message)

    def test_seq_len_mismatch_names_seq_len_and_path(self):
        payload = _payload(sm.TRAIN_CONFIG)
        payload["seq_len"] += 1
        with self.assertRaises(ValueError) as ctx:
            sm.validate_checkpoint(payload, sm.TRAIN_CONFIG, CHECKPOINT)
        message = str(ctx.exception)
        self.assertIn("seq_len", message)
        self.assertIn(CHECKPOINT, message)

    def test_section_times_mismatch_names_section_times_and_path(self):
        payload = _payload(sm.TRAIN_CONFIG)
        payload["section_times"] = payload["section_times"][:-1]
        with self.assertRaises(ValueError) as ctx:
            sm.validate_checkpoint(payload, sm.TRAIN_CONFIG, CHECKPOINT)
        message = str(ctx.exception)
        self.assertIn("section_times", message)
        self.assertIn(CHECKPOINT, message)

    def test_config_hash_mismatch_raises(self):
        payload = _payload(sm.TRAIN_CONFIG)
        payload["config_hash"] = "0" * 64
        with self.assertRaises(ValueError) as ctx:
            sm.validate_checkpoint(payload, sm.TRAIN_CONFIG, CHECKPOINT)
        message = str(ctx.exception)
        self.assertIn("config_hash", message)
        self.assertIn(CHECKPOINT, message)

    def test_all_mismatches_are_reported_in_one_error(self):
        payload = _payload(sm.TRAIN_CONFIG)
        payload["features"] = payload["features"][:-1]
        payload["seq_len"] += 1
        payload["section_times"] = payload["section_times"][:-1]
        payload["config_hash"] = "0" * 64
        with self.assertRaises(ValueError) as ctx:
            sm.validate_checkpoint(payload, sm.TRAIN_CONFIG, CHECKPOINT)
        message = str(ctx.exception)
        for key in ("features", "seq_len", "section_times", "config_hash"):
            self.assertIn(key, message)
        self.assertIn(CHECKPOINT, message)


class ValidateConfigTest(unittest.TestCase):
    def test_shipped_config_is_valid(self):
        sm.validate_config(sm.TRAIN_CONFIG)
        sm.validate_config(json.loads(json.dumps(sm.TRAIN_CONFIG)))

    def test_missing_key_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg.pop("seq_len")
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("seq_len", str(ctx.exception))

    def test_unknown_feature_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["features"] = list(cfg["features"]) + ["not_a_feature"]
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("not_a_feature", str(ctx.exception))

    def test_non_positive_epochs_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["epochs"] = 0
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("epochs", str(ctx.exception))

    def test_empty_seeds_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["seeds"] = []
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("seeds", str(ctx.exception))

    def test_unsorted_section_times_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["section_times"] = list(reversed(cfg["section_times"]))
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("section_times", str(ctx.exception))

    def test_duplicate_section_times_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["section_times"] = cfg["section_times"] + [cfg["section_times"][0]]
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("section_times", str(ctx.exception))

    def test_val_start_not_after_train_start_raises(self):
        # design 里写的 "val_start <= train_end" 会拒绝随包 config (train_end
        # 是数据区间末端, val 窗口在区间内部); 真正要保证的是验证集晚于训练起点。
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["val_start"] = cfg["train_start"]
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("val_start", str(ctx.exception))

    def test_val_end_after_train_end_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["val_end"] = "2025-01-01"
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("val_end", str(ctx.exception))

    def test_unknown_arch_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["arch"] = "lstm"
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("arch", str(ctx.exception))

    def test_patch_len_over_seq_len_raises(self):
        cfg = copy.deepcopy(sm.TRAIN_CONFIG)
        cfg["patch_len"] = cfg["seq_len"] + 1
        with self.assertRaises(ValueError) as ctx:
            sm.validate_config(cfg)
        self.assertIn("patch_len", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
