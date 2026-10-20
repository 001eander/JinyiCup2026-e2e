"""提交包形状: 一个 Python 模块、四项公开接口、Notebook 只依赖它。

源码与 JSON 检查用例在没有 numpy/pandas/torch/dai 的解释器里也跑; 桩只用于导入
submission_main。
运行: python -m unittest discover -s tests -v
"""

import ast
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
SCRIPTS = os.path.join(REPO, "scripts")
DOCS = [
    os.path.join(REPO, ".agents", "skills", "bigquant-aistudio", "SKILL.md"),
    os.path.join(REPO, ".agents", "skills", "bigquant-aistudio", "references",
                 "jinyi-cup-2026.md"),
]
PUBLIC = ["main", "train_and_save", "MODEL_PATH", "TRAIN_CONFIG"]
ROOT_MODULES = {"submission_main.py"}
DEV_SCRIPTS = {"train_dev.py"}
NOTEBOOK_IMPORTS = {"os", "submission_main", "bigmodule"}


class ModuleShapeTest(unittest.TestCase):
    def test_public_interface_is_exactly_four_names(self):
        self.assertEqual(sm.__all__, PUBLIC)

    def test_repo_root_holds_only_the_submission_module(self):
        found = {name for name in os.listdir(REPO) if name.endswith(".py")}
        self.assertEqual(found, ROOT_MODULES)

    def test_scripts_hold_only_the_dev_driver(self):
        found = {name for name in os.listdir(SCRIPTS) if name.endswith(".py")}
        self.assertEqual(found, DEV_SCRIPTS)

    def test_module_takes_data_only_from_datasources(self):
        src = inspect.getsource(sm)
        for forbidden in ("os.environ", "JYC_"):
            with self.subTest(token=forbidden):
                self.assertNotIn(forbidden, src)

    def test_main_only_infers(self):
        src = inspect.getsource(sm.main)
        for forbidden in ("fit_ensemble", "train_and_save"):
            with self.subTest(token=forbidden):
                self.assertNotIn(forbidden, src)


class RetrainingPremiseTest(unittest.TestCase):
    """平台加载 checkpoint 只做推理; 训练入口只为复现和合规检查存在 (ADR-0005)。"""

    def test_module_docstring_states_the_premise(self):
        doc = sm.__doc__ or ""
        for token in ("从不重训", "train_and_save", "复现"):
            with self.subTest(token=token):
                self.assertIn(token, doc)

    def test_train_and_save_docstring_states_the_premise(self):
        doc = sm.train_and_save.__doc__ or ""
        for token in ("从不", "复现"):
            with self.subTest(token=token):
                self.assertIn(token, doc)

    def test_skill_docs_do_not_claim_platform_retraining(self):
        for path in DOCS:
            with self.subTest(doc=os.path.basename(path)):
                with open(path, "r", encoding="utf-8") as fh:
                    text = fh.read()
                self.assertNotIn("从零重训", text)
                self.assertIn("从不重训", text)
                for name in ("submission_main.py", "e2e_predict.ipynb",
                             "transformer_model.json", "config.json"):
                    self.assertIn(name, text)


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

        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        self.assertEqual(modules, NOTEBOOK_IMPORTS)

    def test_notebook_has_checkpoint_branch(self):
        _, code = self._load()
        self.assertIn("os.path.exists(MODEL_PATH)", code)
        self.assertIn("train_and_save(datasources)", code)
        self.assertIn("main(datasources", code)
        self.assertIn('factor_data["date"]', code)
        self.assertIn("M.jyc_eval._latest(factor_data=factor_data,", code)
        self.assertIn("start_date=start_date", code)


if __name__ == "__main__":
    unittest.main()
