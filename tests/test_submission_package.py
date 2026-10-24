"""提交包形状: 多文件源码包、四项薄入口公开接口、Notebook 只依赖薄入口。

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
PACKAGE = os.path.join(REPO, "jinyicup")
PACKAGE_MODULES = {
    "__init__.py", "api.py", "bars.py", "checkpoint.py", "config.py",
    "datasources.py", "features.py", "inference.py", "metrics.py", "models.py",
    "targets.py", "training.py",
}


class ModuleShapeTest(unittest.TestCase):
    def test_public_interface_is_exactly_four_names(self):
        self.assertEqual(sm.__all__, PUBLIC)

    def test_repo_root_holds_only_the_submission_module(self):
        found = {name for name in os.listdir(REPO) if name.endswith(".py")}
        self.assertEqual(found, ROOT_MODULES)

    def test_scripts_hold_only_the_dev_driver(self):
        found = {name for name in os.listdir(SCRIPTS) if name.endswith(".py")}
        self.assertEqual(found, DEV_SCRIPTS)

    def test_package_contains_exactly_the_source_modules(self):
        found = {name for name in os.listdir(PACKAGE) if name.endswith(".py")}
        self.assertEqual(found, PACKAGE_MODULES)

    def test_entry_is_only_four_reexports_and_all(self):
        with open(os.path.join(REPO, "submission_main.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        statements = [node for node in tree.body if not isinstance(node, ast.Expr)]
        self.assertEqual(len(statements), 2)
        self.assertIsInstance(statements[0], ast.ImportFrom)
        self.assertEqual(statements[0].module, "jinyicup")
        self.assertEqual({alias.name for alias in statements[0].names}, set(PUBLIC))
        self.assertIsInstance(statements[1], ast.Assign)

    def test_relative_import_closure_stays_inside_package(self):
        imported = set()
        for name in PACKAGE_MODULES:
            with open(os.path.join(PACKAGE, name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level:
                    self.assertEqual(node.level, 1, f"{name} 使用了包外相对导入")
                    self.assertIn(node.module + ".py", PACKAGE_MODULES)
                    imported.add(node.module + ".py")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("jinyicup"),
                                         f"{name} 混用了绝对包导入")
        self.assertEqual(imported, PACKAGE_MODULES - {"__init__.py"})

    def test_module_takes_data_only_from_datasources(self):
        sources = [inspect.getsource(sm)]
        for name in PACKAGE_MODULES:
            with open(os.path.join(PACKAGE, name), encoding="utf-8") as fh:
                sources.append(fh.read())
        src = "\n".join(sources)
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
