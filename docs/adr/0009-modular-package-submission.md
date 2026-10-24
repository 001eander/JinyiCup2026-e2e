# 模块化 Python 包与多文件提交

## Context

单个 `submission_main.py` 随特征、模型、训练与推理职责增长而难以导航和验证。平台支持从 AIStudio 文件树勾选多个文件，因此可以把职责拆成包内模块，但必须用固定清单避免漏勾；旧决策见 [ADR-0001](0001-four-file-package-with-one-python-module.md)。

## Decision

提交代码拆为 `jinyicup/` 包，根 `submission_main.py` 保留平台入口。固定提交包由 12 个包内文件和根目录 `submission_main.py`、`e2e_predict.ipynb`、`transformer_model.json`、`config.json` 组成，完整清单见 [`docs/submission-files.md`](../submission-files.md)。

每次提交必须全选清单中的 16 个文件。提交前在仅含提交文件的干净目录执行 clean import，验证 `jinyicup.api` 与 `submission_main` 均可加载；checkpoint 与默认 `config.json` 的一致性要求不变。

## Considered Options

- 继续单模块四文件包：清单较短，但单文件持续膨胀，职责边界和独立验证困难。
- 自由拆分、不固定清单：代码组织灵活，但人工勾选容易漏文件，不采用。

## Consequences

代码按配置、数据、特征、模型、训练、推理等职责导航，包内模块可独立检查。代价是提交文件从 4 个增至 16 个，必须依赖固定清单、全选核对和 clean import 防止漏包或导入路径问题。

本 ADR 只决定结构与提交流程，不代表已经重训、提交或通过最终验证；验证结果登记到 [2026-10-24 模块化重构实验页](../experiments/2026-10-24-modular-refactor.md)。

## Status

accepted；supersedes [ADR-0001](0001-four-file-package-with-one-python-module.md)。
