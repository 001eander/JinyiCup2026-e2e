# 提交包是四个文件，其中只有一个 Python 模块

## Context

平台提交是手勾文件，漏勾一个就交出一个不完整的包。规则要求的训练脚本、推理脚本、超参配置、随机种子和权重，在四个文件里就能覆盖。

## Decision

特征、模型、指标、训练、推理全部放进一个 Python 模块 `submission_main.py`，配上提交 Notebook `e2e_predict.ipynb`、checkpoint `transformer_model.json` 和 `config.json`，并删掉当时那份依赖清单文件。

## Considered Options

按职责拆成 bars、metrics、fit 三个模块。代码更好导航，但提交清单从四项变成六项，而漏勾已经出过一次问题（当时漏的是股票代码映射文件）。

## Consequences

模块约 1100 行，可读性只能靠文件内分段和公开 interface 维持，改动时要靠 GLOSSARY 和 ADR 对齐词汇。换来的是提交清单只有四项，勾选不会漏。

## Status

superseded by [ADR-0009：模块化 Python 包与多文件提交](0009-modular-package-submission.md)。本文保留单模块方案的历史背景，不再作为当前提交清单。
