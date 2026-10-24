"""唯一 arch 注册表在配置、构建和 checkpoint 加载间共享。"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401

from jinyicup import checkpoint, config, models  # noqa: E402


class ArchRegistryTest(unittest.TestCase):
    def test_config_uses_the_models_registry_order(self):
        self.assertIs(config.ARCHS, models.ARCHS)
        self.assertEqual(config.ARCHS, tuple(models.ARCH_REGISTRY))

    def test_build_model_constructs_through_registry(self):
        marker = object()
        cfg = {"arch": "transformer", "seq_len": 2, "d_model": 8, "nhead": 2,
               "nlayers": 1, "dropout": 0.0, "cross_layers": 0, "pool": "mean"}
        with mock.patch.dict(models.ARCH_REGISTRY, {"transformer": lambda **kwargs: marker}):
            self.assertIs(models.build_model(cfg, 2), marker)

    def test_load_checkpoint_constructs_through_registry(self):
        class FakeModel:
            def __init__(self, **kwargs):
                self.cfg = dict(arch="transformer", **kwargs)

            def load_state_dict(self, state):
                self.state = state

            def eval(self):
                return self

        cfg = {"features": ["f0", "f1"], "seq_len": 2,
               "section_times": ["09:30", "10:00"]}
        payload = {
            "features": cfg["features"], "seq_len": 2,
            "section_times": cfg["section_times"], "config": cfg,
            "config_hash": config.config_hash(cfg),
            "models": [{"cfg": {"n_feat": 2, "seq_len": 2}, "state_dict": {}}],
            "metrics": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            with mock.patch.dict(models.ARCH_REGISTRY, {"transformer": FakeModel}):
                loaded, _ = checkpoint.load_checkpoint(path, cfg)
        self.assertEqual(len(loaded), 1)
        self.assertIsInstance(loaded[0], FakeModel)
        self.assertEqual(loaded[0].state, {})
        self.assertEqual(loaded[0].cfg["arch"], "transformer")


if __name__ == "__main__":
    unittest.main()
