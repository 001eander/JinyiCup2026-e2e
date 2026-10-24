"""开发训练脚本的可选 metrics-json 报告。"""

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

from scripts import train_dev  # noqa: E402


class _Dates:
    def nunique(self):
        return 2


class _Factor:
    def __len__(self):
        return 3

    def __getitem__(self, key):
        self.key = key
        return _Dates()

    def to_csv(self, path, index=False):
        self.csv = (path, index)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("date,instrument,factor\n")


class MetricsJsonTest(unittest.TestCase):
    def test_writes_run_metadata_and_preserves_overrides(self):
        factor = _Factor()
        cfg = {"val_start": "2022-01-01", "val_end": "2022-03-01"}
        metrics = {"val_ic": 0.1, "val_ir": 0.2, "n_val_sections": 4}
        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "config.json")
            checkpoint = os.path.join(tmp, "model.json")
            factor_csv = os.path.join(tmp, "out", "factor.csv")
            metrics_json = os.path.join(tmp, "report", "metrics.json")
            argv = ["--config", config_path, "--checkpoint", checkpoint,
                    "--factor-csv", factor_csv, "--metrics-json", metrics_json,
                    "--val-start", "2022-02-01", "--val-end", "2022-02-15"]
            with mock.patch("jinyicup.load_config", return_value=cfg) as load_config, \
                    mock.patch("jinyicup.train_and_save") as train, \
                    mock.patch("jinyicup.predict_factor", return_value=factor) as predict, \
                    mock.patch("jinyicup.load_checkpoint",
                               return_value=([], {"metrics": metrics})) as load_checkpoint, \
                    mock.patch("jinyicup.config_hash", return_value="abc123"):
                result = train_dev.main(argv)
            with open(metrics_json, encoding="utf-8") as fh:
                report = json.load(fh)

            self.assertIs(result, factor)
            load_config.assert_called_once_with(config_path)
            train.assert_called_once_with(train_dev.DEV_DATASOURCES,
                                          config_path=config_path,
                                          checkpoint_path=checkpoint)
            predict.assert_called_once_with(train_dev.DEV_DATASOURCES,
                                            "2022-02-01", "2022-02-15",
                                            checkpoint_path=checkpoint, config=cfg)
            load_checkpoint.assert_called_once_with(checkpoint, cfg)
            self.assertEqual(report, {
                "config_path": os.path.abspath(config_path),
                "config_hash": "abc123",
                "checkpoint": os.path.abspath(checkpoint),
                "factor_csv": os.path.abspath(factor_csv),
                "val_start": "2022-02-01",
                "val_end": "2022-02-15",
                "checkpoint_metrics": metrics,
                "rows": 3,
                "sections": 2,
            })
            self.assertEqual(factor.csv, (factor_csv, False))
            self.assertEqual(factor.key, "date")


if __name__ == "__main__":
    unittest.main()
