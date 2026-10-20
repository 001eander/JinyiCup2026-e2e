# 包内只认 datasources 注入的表，不兼容本地裁剪表

## Context

评测环境没有正式行情表的权限，任何写死的行情表名都会让 `main()` 报错。本地裁剪表（28 列）的适配只是为了在本地用下载数据调试，那段代码占了最近改动的大头，还在模块级缓存里记住表结构。

## Decision

包内只解析 `datasources` 注入的表，只支持全字段结构；注入的表缺 `instrument` 或 `pre_close`、盘口不足 5 档时直接报错，错误信息带上物理表名。股票池是元数据，允许在调用点写死兜底表 `cpt_jyc_2026_instruments`。删除所有 `JYC_*_TABLE` 环境变量读取。

## Consequences

包内不再需要把 `instrument_id` 映射回代码的静态文件，也不能在本地用下载数据跑 `main()`。本地调试的能力移出提交树，容器里用开发容器的全字段表。

## Status

accepted
