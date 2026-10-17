"""提交包形状: 一个 Python 模块、四项公开接口、Notebook 只依赖它。

源码与 JSON 检查用例在没有 numpy/pandas/torch/dai 的解释器里也跑; 桩只用于导入
submission_main。
运行: python -m unittest discover -s tests -v
"""

import ast
import importlib.util
import inspect
import json
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tests import stubs  # noqa: E402,F401  (先装桩, 再导入被测模块)

import submission_main as sm  # noqa: E402

NOTEBOOK = os.path.join(REPO, "e2e_predict.ipynb")
PUBLIC = ["main", "train_and_save", "MODEL_PATH", "TRAIN_CONFIG"]
LEGACY_MODULES = ("e2e_pipeline", "e2e_model")


class ModuleShapeTest(unittest.TestCase):
    def test_public_interface_is_exactly_four_names(self):
        self.assertEqual(sm.__all__, PUBLIC)

    def test_legacy_modules_do_not_exist(self):
        for name in LEGACY_MODULES:
            with self.subTest(module=name):
                self.assertFalse(os.path.exists(os.path.join(REPO, name + ".py")))
                self.assertIsNone(importlib.util.find_spec(name))

    def test_module_is_self_contained(self):
        src = inspect.getsource(sm)
        for forbidden in LEGACY_MODULES + ("JYC_", "instrument_map",
                                           "_prepare_e2e", "memmap"):
            with self.subTest(token=forbidden):
                self.assertNotIn(forbidden, src)

    def test_main_only_infers(self):
        src = inspect.getsource(sm.main)
        for forbidden in ("fit_ensemble", "train_and_save"):
            with self.subTest(token=forbidden):
                self.assertNotIn(forbidden, src)


class NotebookPackageTest(unittest.TestCase):
    def _load(self):
        with open(NOTEBOOK, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        code = "\n".join("".join(cell["source"]) for cell in nb["cells"]
                         if cell["cell_type"] == "code")
        return nb, code

    def test_notebook_parses_and_imports_only_public_names(self):
        nb, code = self._load()
        self.assertEqual(nb["nbformat"], 4)
        self.assertTrue(code.strip())
        tree = ast.parse(code)
        imports = [node for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module == "submission_main"]
        self.assertEqual(len(imports), 1, "Notebook 只应有一处 submission_main 导入")
        self.assertEqual(sorted(alias.name for alias in imports[0].names), sorted(PUBLIC))
        for legacy in LEGACY_MODULES + ("transformer_train",):
            self.assertNotIn(legacy, code)

    def test_notebook_has_checkpoint_branch(self):
        _, code = self._load()
        self.assertIn("os.path.exists(MODEL_PATH)", code)
        self.assertIn("train_and_save(datasources)", code)
        self.assertIn("main(datasources", code)
        self.assertIn('factor_data["date"]', code)
        self.assertIn("M.jyc_eval._latest(factor_data=factor_data, show=True)", code)


if __name__ == "__main__":
    unittest.main()
