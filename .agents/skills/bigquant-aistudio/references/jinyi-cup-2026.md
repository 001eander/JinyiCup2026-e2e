# 进益资本杯 2026 端到端赛道参考

## 基本信息

- 比赛页:`https://bigquant.com/square/competition/45b41c7a-0ac8-42e9-9fe3-0c33dcfb9bca`
- AIStudio:`https://jinyicapital.bigquant.com/aistudio/`
- 时间线:公榜提交截止 2026-10-29 23:59;私榜候选确认 10-30;私榜评估 11-02 至 11-06
- 数据区间 2020-2024,中证 1000 成分股,1/5/15/30 分钟 K 线加盘口快照

## 标签与截面

- 标签表 `cpt_jyc_2026_vwap`,字段 `date, instrument, vwap_return, vwap, end_price, volume, amount, num_trades`
- `vwap_return` 是未来 30 分钟 VWAP 收益,横截面标准差约 44bp
- 截面时点每天 8 个:09:30 / 10:00 / 10:30 / 11:00 / 11:30 / 13:30 / 14:00 / 14:30
- 30 分钟表 `cpt_jyc_2026_stock_bar30m` 的 bar 结束时刻是 `09:25, 10:00, ..., 15:00`;09:30 截面对应 09:25 的集合竞价 bar,结构与其余截面不同(实测该档 IC 明显偏低)
- 1 分钟表从 `09:16` 开始(含集合竞价),`09:31..11:30`、`13:01..15:00` 连续;5 分钟表从 `09:25` 开始
- 这个市场是强反转的:日内动量 `close/pre_close - 1` 与未来 30 分钟收益的 IC 约 -0.07

## 三类表 (不要混用)

| 类型 | 表名 | 用途 | 结构 |
| --- | --- | --- | --- |
| 开发容器表 | `cpt_jyc_2026_stock_bar1m / 5m / 15m / 30m` | AIStudio 容器里开发、训练 | 42 列;`instrument` + `instrument_id`、`pre_close`、5 档盘口、float 元 |
| 本地表 | `cpt_jyc_2026_e2e_bar1m / 5m / 15m / 30m` | 审核后下载到本地训练 | 28 列;只有 `instrument_id`、无 `pre_close`、3 档盘口、int 分、缺失 `-1` |
| 评测表 | 由 `datasources` 逻辑名注入,物理名随公榜/私榜切换 | 平台重跑 `main` 时的数据 | 云端 stock schema;代码不得写死物理表名 |

- `datasources` 的逻辑名只有 `bar1m / bar5m / bar15m / bar30m`,通过 `datasources["bar1m"]` 取表。
- 股票池可以直接查 `cpt_jyc_2026_instruments`;标签表 `cpt_jyc_2026_vwap` 只用于开发训练。
- 验证集在 `start_date` 之前额外提供一年历史,可用于滚动窗口、滞后项和序列模型;输出仍限制在 `start_date ~ end_date`。
- 如果要在本地表上训练、再在云端评测,特征必须只用两边都有的列:前 3 档盘口、不用 `pre_close`、统一按 `instrument_id` 分组。云端表虽然多出 `pre_close` 和第 4/5 档,预测时也应忽略。

## 数据表

- `cpt_jyc_2026_stock_bar1m / bar5m / bar15m / bar30m`:开发用全字段表,bar1m 共 42 列。含 `instrument` 与 `instrument_id`、`adjust_factor`、`pre_close`、OHLC、`deal_number`、`volume`、`amount`、5 档 `ask/bid_price`、`ask/bid_volume`、`ask/bid_num_orders`。价格是 float 元
- `cpt_jyc_2026_e2e_bar1m / bar5m / bar15m / bar30m`:端到端赛道供下载的裁剪表,共 28 列。只有 `instrument_id`(没有 `instrument`),没有 `pre_close`,盘口只有 3 档;价格/金额是 int32/int64 分(元×100),缺失值为 `-1`。30 分钟 bar 时点与全字段表一致(`09:25, 10:00, ..., 15:00`)。`e2e_pipeline.load_bars` 先按全字段列查,列不存在时自动切到裁剪表:用随包提交的 `instrument_map.json` 把 `instrument_id` 映射回代码,价格转元、`-1` 转 NaN、3 档补成 5 档、用上一交易日收盘和 `adjust_factor` 推 `pre_close`。2022Q1 实测裁剪表 IC 0.1014 / IR 1.218,全字段表 0.1016 / 1.211
- `instrument_map.json`:`instrument_id -> instrument` 的静态映射,从全字段开发表生成。ID 在 2020/2022/2024 间稳定;提交时这个文件必须和 `e2e_pipeline.py` 一起上传
- `cpt_jyc_2026_instruments`:比赛股票池,字段 `date / instrument / name`,每个截面约 999 只;没有 `instrument_id`
- `cpt_jyc_2026_exposure`:风格暴露
- 查询方式:

  ```python
  import dai
  df = dai.query("SELECT ... FROM cpt_jyc_2026_stock_bar30m",
                 filters={"date": [sd, ed], "instrument": insts}).df()
  ```

  大查询按年分块,并且始终带 `instrument` 过滤。漏掉股票池过滤会把全市场的数据拉下来,内存迅速逼近 cgroup 的 16GiB 上限,进程可能被 OOM 杀掉(见 SKILL.md 的"坑"一节)。

## 评分规则

- 五项指标各占 20%:IC 均值、IC_IR、多空夏普、压力场景稳定性(stress_stability)、换手率(越低越好)
- 计分方式:原始指标在所有有效提交里做百分位排名,再加权。换手率独占 20%,高换手因子扣分很重
- 限制:每个截面因子缺失率不超过 40%;不许有 inf;不许有重复的 date+instrument;不许用未来数据;notebook 运行不超过 3 小时;提交环境禁止外部网络

## 交付物

- `main(datasources, start_date, end_date)` 完成全部计算,输出且仅输出 `date / instrument / factor` 三列。赛事介绍文字写的是 `score`,但官方 demo 和已成功评分的提交都用 `factor`,平台按 `factor` 处理
- `date` 必须是约定的 30 分钟采样时点(精确到分钟);每个截面缺失率不超过 40%;不得有重复键、inf 或未来时间
- 验证集环境没有正式行情表的权限: `datasources` 里的表名是唯一数据来源,禁止在代码里写死 `cpt_jyc_2026_stock_bar1m` / `bar30m` / `vwap`。解析不到时应显式报错,不要回退到正式表名。股票池表 `cpt_jyc_2026_instruments` 官方 demo 直接查询,可作为元数据回退
- 模型权重存成 JSON 文本随包提交,不超过 50MB
- 私榜阶段平台在隔离环境用 `train_and_save` 从零重训,冻结后不许改代码、参数、依赖、随机种子。训练脚本必须自成一体、可复现

## jyc_eval 的用法与坑

调用方式:`from bigmodule import M`,然后 `M.jyc_eval._latest(...)`。这是远程模块(BigModule 代理),拿不到源码,接口行为靠实测。

实测结论:

- **因子必须严格按比赛股票池对齐**。多一只没有标签的票,评估会在 `get_section_ic` 里崩掉(`DatetimeArray` 撞 `astype(float)`)。对齐方式:因子表和 `cpt_jyc_2026_vwap` 按 `(date, instrument)` inner join
- `_latest` 只用于开发,正式提交用固定版本(平台会警告 `use _latest for dev only, not for prod`)
- 返回的 Outputs 实例超过 64K 不缓存(警告而已)
- `stress_stability` 对因子取负不是反对称的(-0.24 变 +0.06),它对负值有额外处理
- 评估耗时约 2-4 分钟,其中风格剔除(取残差)占大头
- **本地代理指标只信 IC**:逐截面 rank IC 的均值与平台 ic_mean 量级吻合;换手率的本地代理和平台实测连序关系都对不上,换手只能送平台测

## 上一次会话的成绩基线(平台 2022Q1,288 截面)

| 因子 | ic_ir | ic_mean | sharpe | stress | turnover |
| --- | --- | --- | --- | --- | --- |
| 官方 demo 模型 | -0.131 | -0.008 | -2.32 | -0.242 | 0.110 |
| 手工反转因子 | 1.469 | 0.070 | 47.09 | 1.414 | 0.676 |
| 端到端序列模型(单种子) | 1.770 | 0.091 | 60.72 | 1.715 | 0.707 |
| 端到端序列模型(3 种子集成,w_to=0.3) | 1.769 | 0.093 | 52.36 | 1.653 | 0.642 |

demo 模型 IC 为负的原因:全局池化 z-score 作用于非平稳的价格水平,加上 MSE 拟合原始收益,模型学到了强反转市场里错误的方向。取负后指标精确镜像。
