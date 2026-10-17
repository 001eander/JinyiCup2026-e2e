# 提交表的分数列保持 factor

## Context

规则页写"输出列必须且只能是 date、instrument、score"，但历史提交实测平台按 `factor` 处理，改名会让评分拿不到列。

## Decision

列名保持 `factor`，并在 `submission_main` 的模块 docstring 里记下这个差异。

## Consequences

如果平台某天真改成只认 `score`，所有提交会同时失败，修复是改一行列名映射。

## Status

accepted
