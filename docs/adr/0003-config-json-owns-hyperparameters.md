# config.json 是超参的唯一来源，checkpoint 存快照

## Context

超参原来散在模型常量、pipeline 的 `HP` 字典和两个脚本的 argparse 里，同一个值最多四处手打，拼错的键被 `dict.update` 静默吞掉。

## Decision

超参收进 `config.json`，代码里不再留默认值。`TRAIN_CONFIG` 在模块加载时读一次；`train_and_save` 用调用方给的路径或 `TRAIN_CONFIG`；`main` 永远用 `TRAIN_CONFIG`。训练时把整份配置写进 checkpoint，并附上配置的 sha256；加载时逐项比对 features、`seq_len`、`section_times` 和 hash，任何不一致都报错。

## Consequences

改口径只改 `config.json` 一处，checkpoint 自己带着训练时的配置，复现不需要猜参数。代价是旧 checkpoint 没有 config 快照，加载会报错，必须重训或迁移。

## Status

accepted
