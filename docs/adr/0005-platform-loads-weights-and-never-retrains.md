# 平台加载冻结权重推理，从不重训

## Context

规则明确"公榜阶段平台仅基于参赛者提交的已训练模型权重执行推理，不重新训练模型"，私榜阶段同样是加载冻结权重、运行推理脚本，训练脚本只用于复现与合规检查。仓库里三处文档写的是"平台用 `train_and_save` 在隔离环境从零重训"，据此设计的 API（训练入口写在推理路径里、训练签名接 `datasources`）要按真实角色重新解释。

## Decision

`main(datasources, start_date, end_date)` 只做推理，权重来自随包提交的 checkpoint。训练入口 `train_and_save` 独立存在，Notebook 只在 checkpoint 缺失时调用它。可复现性要求仍然成立：入围后要做自动复现和依赖检查，所以训练脚本必须能在同一环境里跑出同样的权重。

## Consequences

提交 Notebook 的主路径不需要 GPU 训练时间，`main` 的失败面只剩数据读取和推理。代价是 checkpoint 必须和 `config.json` 一起提交，两者不一致时加载直接报错。

## Status

accepted
