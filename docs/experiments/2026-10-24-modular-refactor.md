# 2026-10-24 模块化提交包结构重构

## 范围

本次仅做提交代码与文档的结构重构：将原单模块职责拆入 `jinyicup/` 包，保留根入口 `submission_main.py`，并采用 ADR-0009 的多文件提交清单。

- config / hash：默认 `config.json`；hash 保持 `e7d5dd862042deb9f19d70525d80c9a49f959ef6e2e83e6be8df331e182434cb`，本次未重训
- commit：本次模块化重构提交（当前 `HEAD`）
- 训练、验证区间与种子：沿用既有 checkpoint，本次未重训
- 产物：沿用 `transformer_model.json`，未生成新模型产物
- 本地 / 中性化 / 平台指标：未产生新结果
- submission id：未提交

## 结论与下一步

结构决策与固定文件清单分别见 [ADR-0009](../adr/0009-modular-package-submission.md) 和 [`docs/submission-files.md`](../submission-files.md)。本次未重训、未公榜，不改变既有因子或指标结论。

## 验证

- `.venv/Scripts/python.exe -m unittest discover -s tests -v`：96 项全部通过，无跳过。
- 重构前后加载同一随包 checkpoint：10 个成员的 `state_dict` 键一致，固定输入预测最大绝对差为 0；config hash 不变。
- 仅复制提交清单中的源码、config 和 checkpoint 到干净目录，补齐运行时 `dai` 桩后导入成功；使用真实 10 模型 checkpoint 和合成张量完成一次 `main` 推理，输出 55 行，全部有限且无重复键。该检查替代平台数据，只验证多文件导入、checkpoint 和推理链路。
- 所有包源码通过 Python 3.11 语法解析；未在 AIStudio 云端运行，未消耗公榜提交。
