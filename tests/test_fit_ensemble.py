"""训练循环契约: fit_ensemble 是唯一实现, 训练入口不再自带循环。

没有真实 numpy/pandas/torch 的解释器跳过数值用例; 源码检查用例在桩环境里也跑。
运行: python -m unittest discover -s tests -v
"""

import inspect
import math
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入被测模块)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jinyicup.api import main  # noqa: E402
from jinyicup.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from jinyicup.models import (  # noqa: E402
    DualTimesFieldModel, FttModel, ITransformerModel, MasterModel, PatchTSTModel,
    SeqModel, TcnModel, TSMixerModel,
)
from jinyicup.training import fit_ensemble, train_and_save  # noqa: E402

NUMPY_IS_STUB = bool(getattr(np, "__is_stub__", False))
TORCH_IS_STUB = not hasattr(torch, "manual_seed")
requires_real = unittest.skipIf(NUMPY_IS_STUB or TORCH_IS_STUB, "需要真实的 numpy/pandas/torch")

SECTIONS, NAMES, N_FEAT, SEQ = 20, 55, 2, 2


def _synthetic():
    """20 个 section x 55 只股票 x 2 个特征, 标签是特征的已知线性组合。"""
    rng = np.random.default_rng(7)
    feats = rng.normal(size=(SECTIONS, NAMES, N_FEAT)).astype(np.float32)
    noise = 0.05 * rng.normal(size=(SECTIONS, NAMES)).astype(np.float32)
    y = (2.0 * feats[..., 0] + 1.5 * feats[..., 1] + noise).astype(np.float32)
    sections = np.datetime64("2022-01-04T09:30") + np.arange(SECTIONS) * np.timedelta64(30, "m")
    return feats, y, sections


@requires_real
class FitEnsembleTest(unittest.TestCase):
    def test_returns_one_model_and_finite_validation_metrics(self):
        feats, y, sections = _synthetic()
        calls = []

        def accessor(i):
            calls.append(int(i))
            i = int(i)
            lo = max(0, i - SEQ + 1)
            window = np.zeros((SEQ, NAMES, N_FEAT), dtype=np.float32)
            chunk = feats[lo:i + 1]
            window[SEQ - len(chunk):] = chunk
            return np.ascontiguousarray(window), None

        targets = {"y": y, "sections": sections,
                   "train": np.arange(SEQ - 1, 16), "val": np.arange(16, SECTIONS),
                   "train_sub": np.arange(SEQ - 1, 16)}
        cfg = {"seq_len": SEQ, "d_model": 8, "nhead": 2, "nlayers": 1, "dropout": 0.0,
               "weight_decay": 1e-4, "w_mse": 1.0, "w_to": 0.3, "epochs": 1,
               "steps": 2, "ksec": 2, "lr": 1e-3, "seeds": [0], "features": ["f0", "f1"]}

        models, metrics = fit_ensemble(accessor, targets, cfg, log=lambda *a, **k: None)

        self.assertEqual(len(models), 1)
        self.assertEqual(metrics["n_val_sections"], 4)
        self.assertTrue(math.isfinite(metrics["val_ic"]))
        self.assertTrue(math.isfinite(metrics["val_ir"]))
        for key in ("val_ic", "val_ir", "turnover", "n_val_sections"):
            self.assertIn(key, metrics)
        self.assertTrue(calls, "accessor 应该被调用")

    def test_patchtst_arch_trains_and_roundtrips(self):
        feats, y, sections = _synthetic()

        def accessor(i):
            i = int(i)
            lo = max(0, i - SEQ + 1)
            window = np.zeros((SEQ, NAMES, N_FEAT), dtype=np.float32)
            chunk = feats[lo:i + 1]
            window[SEQ - len(chunk):] = chunk
            return np.ascontiguousarray(window), None

        targets = {"y": y, "sections": sections,
                   "train": np.arange(SEQ - 1, 16), "val": np.arange(16, SECTIONS),
                   "train_sub": np.arange(SEQ - 1, 16)}
        cfg = {"arch": "patchtst", "seq_len": SEQ, "patch_len": 1, "patch_stride": 1,
               "d_model": 8, "nhead": 2, "nlayers": 1, "dropout": 0.0,
               "weight_decay": 1e-4, "w_mse": 1.0, "w_to": 0.3, "epochs": 1,
               "steps": 2, "ksec": 2, "lr": 1e-3, "seeds": [0], "features": ["f0", "f1"]}

        models, metrics = fit_ensemble(accessor, targets, cfg, log=lambda *a, **k: None)

        self.assertEqual(len(models), 1)
        self.assertIsInstance(models[0], PatchTSTModel)
        self.assertTrue(math.isfinite(metrics["val_ir"]))

        # 存读一圈后结构按 arch 分发, 预测逐元素一致 (fp16 编码内)。
        full_cfg = {"features": ["f0", "f1"], "seq_len": SEQ,
                    "section_times": ["09:30", "10:00"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            save_checkpoint(models, path, full_cfg, metrics)
            loaded, _ = load_checkpoint(path, full_cfg)
        self.assertIsInstance(loaded[0], PatchTSTModel)
        x = torch.from_numpy(feats[:1].transpose(1, 0, 2))
        models[0].cpu()
        with torch.no_grad():
            a = models[0](x).numpy()
            b = loaded[0](x).numpy()
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-3)

    def test_master_arch_trains_and_roundtrips(self):
        feats, y, sections = _synthetic()
        market = np.random.default_rng(3).normal(size=(SECTIONS, 1)).astype(np.float32)

        def accessor(i):
            i = int(i)
            lo = max(0, i - SEQ + 1)
            window = np.zeros((SEQ, NAMES, N_FEAT), dtype=np.float32)
            mkt = np.zeros((SEQ, 1), dtype=np.float32)
            chunk = feats[lo:i + 1]
            window[SEQ - len(chunk):] = chunk
            mkt[SEQ - len(chunk):] = market[lo:i + 1]
            return np.ascontiguousarray(window), np.ascontiguousarray(mkt)

        targets = {"y": y, "sections": sections,
                   "train": np.arange(SEQ - 1, 16), "val": np.arange(16, SECTIONS),
                   "train_sub": np.arange(SEQ - 1, 16)}
        cfg = {"arch": "master", "seq_len": SEQ, "d_model": 8, "nhead": 2,
               "nlayers": 1, "cross_layers": 1, "gate_beta": 2.0, "dropout": 0.0,
               "weight_decay": 1e-4, "w_mse": 1.0, "w_to": 0.3, "epochs": 1,
               "steps": 2, "ksec": 2, "lr": 1e-3, "seeds": [0],
               "features": ["ret1", "f0"]}

        models, metrics = fit_ensemble(accessor, targets, cfg, log=lambda *a, **k: None)

        self.assertEqual(len(models), 1)
        self.assertIsInstance(models[0], MasterModel)
        self.assertEqual(models[0].cfg["market_feat"], 1)
        self.assertTrue(math.isfinite(metrics["val_ir"]))

        full_cfg = {"features": ["ret1", "f0"], "seq_len": SEQ,
                    "section_times": ["09:30", "10:00"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            save_checkpoint(models, path, full_cfg, metrics)
            loaded, _ = load_checkpoint(path, full_cfg)
        self.assertIsInstance(loaded[0], MasterModel)
        x = torch.from_numpy(feats[:1].transpose(1, 0, 2))
        mkt = torch.from_numpy(market[:1].reshape(1, 1, 1))
        models[0].cpu()
        with torch.no_grad():
            a = models[0](x, mkt).numpy()
            b = loaded[0](x, mkt).numpy()
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-3)

    def test_tcn_and_ftt_archs_train_and_roundtrip(self):
        feats, y, sections = _synthetic()

        def accessor(i):
            i = int(i)
            lo = max(0, i - SEQ + 1)
            window = np.zeros((SEQ, NAMES, N_FEAT), dtype=np.float32)
            chunk = feats[lo:i + 1]
            window[SEQ - len(chunk):] = chunk
            return np.ascontiguousarray(window), None

        targets = {"y": y, "sections": sections,
                   "train": np.arange(SEQ - 1, 16), "val": np.arange(16, SECTIONS),
                   "train_sub": np.arange(SEQ - 1, 16)}
        base = {"seq_len": SEQ, "d_model": 8, "nhead": 2, "nlayers": 1, "dropout": 0.0,
                "weight_decay": 1e-4, "w_mse": 1.0, "w_to": 0.3, "epochs": 1,
                "steps": 2, "ksec": 2, "lr": 1e-3, "seeds": [0], "features": ["f0", "f1"]}
        full_cfg = {"features": ["f0", "f1"], "seq_len": SEQ,
                    "section_times": ["09:30", "10:00"]}
        # 推理时成员的窗口总是按自己的 seq_len 切片; 这里也喂满 SEQ 根 bar,
        # itransformer 的 Linear(seq_len) 嵌入不允许更短的窗口。
        x = torch.from_numpy(feats[:SEQ].transpose(1, 0, 2))
        for arch, cls in (("tcn", TcnModel), ("ftt", FttModel),
                          ("itransformer", ITransformerModel),
                          ("tsmixer", TSMixerModel),
                          ("dualtimesfield", DualTimesFieldModel)):
            cfg = dict(base, arch=arch)
            models, metrics = fit_ensemble(accessor, targets, cfg,
                                              log=lambda *a, **k: None)
            self.assertEqual(len(models), 1)
            self.assertIsInstance(models[0], cls)
            self.assertTrue(math.isfinite(metrics["val_ir"]))
            if arch == "dualtimesfield":
                models[0].set_epoch(3)
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "m.json")
                save_checkpoint(models, path, full_cfg, metrics)
                loaded, _ = load_checkpoint(path, full_cfg)
            self.assertIsInstance(loaded[0], cls)
            if arch == "dualtimesfield":
                self.assertEqual(loaded[0].current_epoch.item(), 3)
            models[0].cpu()
            with torch.no_grad():
                a = models[0](x).numpy()
                b = loaded[0](x).numpy()
            atol = 0.02 if arch == "dualtimesfield" else 1e-3
            np.testing.assert_allclose(a, b, rtol=1e-2, atol=atol)

    def _tiny_models(self):
        seq = SeqModel(n_feat=2, seq_len=2, d_model=8, nhead=2, nlayers=1,
                          dropout=0.0)
        pat = PatchTSTModel(n_feat=2, seq_len=4, d_model=8, nhead=2, nlayers=1,
                               dropout=0.0, patch_len=2, patch_stride=2)
        return seq, pat

    def test_mixed_arch_checkpoint_roundtrips(self):
        seq, pat = self._tiny_models()
        cfg = {"features": ["f0", "f1"], "seq_len": 4,
               "section_times": ["09:30", "10:00"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            save_checkpoint([seq, pat], path, cfg, {})
            loaded, _ = load_checkpoint(path, cfg)
        self.assertEqual([type(m) for m in loaded], [SeqModel, PatchTSTModel])
        self.assertEqual([int(m.cfg["seq_len"]) for m in loaded], [2, 4])

    def test_member_seq_len_over_config_raises(self):
        seq, pat = self._tiny_models()
        cfg = {"features": ["f0", "f1"], "seq_len": 3,
               "section_times": ["09:30", "10:00"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            save_checkpoint([seq, pat], path, cfg, {})
            with self.assertRaises(ValueError) as ctx:
                load_checkpoint(path, cfg)
        self.assertIn("seq_len", str(ctx.exception))

    def test_member_n_feat_over_config_raises(self):
        seq = SeqModel(n_feat=3, seq_len=2, d_model=8, nhead=2, nlayers=1,
                          dropout=0.0)
        cfg = {"features": ["f0", "f1"], "seq_len": 2,
               "section_times": ["09:30", "10:00"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            save_checkpoint([seq], path, cfg, {})
            with self.assertRaises(ValueError) as ctx:
                load_checkpoint(path, cfg)
        self.assertIn("特征数", str(ctx.exception))


TRAINING_TOKENS = ("for ep", "for epoch", "loss.backward", "AdamW",
                   "clip_grad_norm_", "CosineAnnealingLR")


class TrainAndSaveHasNoLoopTest(unittest.TestCase):
    def test_train_and_save_delegates_to_fit_ensemble(self):
        src = inspect.getsource(train_and_save)
        for forbidden in TRAINING_TOKENS:
            self.assertNotIn(forbidden, src)
        self.assertIn("fit_ensemble", src)

    def test_main_never_trains(self):
        src = inspect.getsource(main)
        for forbidden in TRAINING_TOKENS + ("fit_ensemble", "train_and_save"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main()
