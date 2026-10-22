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

## 两类表 (不要混用)

| 类型 | 表名 | 用途 | 结构 |
| --- | --- | --- | --- |
| 开发容器表 | `cpt_jyc_2026_stock_bar1m / 5m / 15m / 30m` | AIStudio 容器里开发、训练 | 42 列;`instrument` + `instrument_id`、`pre_close`、5 档盘口、float 元 |
| 评测表 | 由 `datasources` 逻辑名注入,物理名随公榜/私榜切换 | 平台重跑 `main` 时的数据 | 云端 stock schema;代码不得写死物理表名 |

- `datasources` 是平台注入的映射;包内用 `submission_main.resolve_table` 按逻辑键 `bar1m / bar5m / bar15m / bar30m / instruments / vwap` 解析物理表名。解析不到行情表时抛 `KeyError`,不回退到写死的行情表。
- 股票池可以直接查 `cpt_jyc_2026_instruments`(唯一允许写死的元数据表);标签表 `cpt_jyc_2026_vwap` 只在开发容器训练时使用。
- 验证集在 `start_date` 之前额外提供一年历史,可用于滚动窗口、滞后项和序列模型;输出仍限制在 `start_date ~ end_date`。
- 结构只认一种:全字段表。注入表缺 `instrument`、`pre_close` 或盘口不足 5 档时直接报错并带上物理表名,不做列裁剪,也不做结构转换。

## 数据表

- `cpt_jyc_2026_stock_bar1m / bar5m / bar15m / bar30m`:开发用全字段表,bar1m 共 42 列。含 `instrument` 与 `instrument_id`、`adjust_factor`、`pre_close`、OHLC、`deal_number`、`volume`、`amount`、5 档 `ask/bid_price`、`ask/bid_volume`、`ask/bid_num_orders`。价格是 float 元
- `cpt_jyc_2026_instruments`:比赛股票池,字段 `date / instrument / name`,每个截面约 999 只;没有 `instrument_id`
- `cpt_jyc_2026_exposure`:风格暴露;开发容器无权限,平台评估内部使用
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
- 提交包只有四个文件:`submission_main.py`、`e2e_predict.ipynb`、`transformer_model.json`、`config.json`。checkpoint 是 JSON 文本,不超过 50MB;config 是超参的唯一来源,checkpoint 里带着训练时那份快照,任何一项对不上加载就报错
- 平台加载随包提交的 checkpoint 后只做推理,从不重训(ADR-0005)。`train_and_save` 只在本地和开发容器里跑,用于复现与合规检查:冻结后不许改代码、参数、依赖、随机种子,训练入口必须自成一体、可复现

## jyc_eval 的用法与坑

调用方式:`from bigmodule import M`,然后 `M.jyc_eval._latest(...)`。这是远程模块(BigModule 代理),拿不到源码,接口行为靠实测。

实测结论:

- **因子必须严格按比赛股票池对齐**。多一只没有标签的票,评估会在 `get_section_ic` 里崩掉(`DatetimeArray` 撞 `astype(float)`)。对齐方式:因子表和 `cpt_jyc_2026_vwap` 按 `(date, instrument)` inner join
- `_latest` 只用于开发,正式提交用固定版本(平台会警告 `use _latest for dev only, not for prod`)
- 返回的 Outputs 实例超过 64K 不缓存(警告而已)
- `stress_stability` 对因子取负不是反对称的(-0.24 变 +0.06),它对负值有额外处理
- 评估耗时约 2-4 分钟,其中风格剔除(取残差)占大头
- **本地代理指标只信 IC**:逐截面 rank IC 的均值与平台 ic_mean 量级吻合;换手率的本地代理和平台实测连序关系都对不上,换手只能送平台测。IC_IR/Sharpe/Stress 的本地提升也不保证平台
- **平台公榜区间是 2022-01-01 至 2022-03-01 23:59:59,共 288 个截面**。`predict_factor` 的 `end_date` 必须带 `23:59:59`;传 `2022-03-01` 只输出 280 个截面,`jyc_eval._latest` 带 start/end 时会报 `DataValidationError`

## 上一次会话的成绩基线(平台 2022Q1,288 截面)

| 因子 | ic_ir | ic_mean | sharpe | stress | turnover |
| --- | --- | --- | --- | --- | --- |
| 官方 demo 模型 | -0.131 | -0.008 | -2.32 | -0.242 | 0.110 |
| 手工反转因子 | 1.469 | 0.070 | 47.09 | 1.414 | 0.676 |
| 端到端序列模型(单种子) | 1.770 | 0.091 | 60.72 | 1.715 | 0.707 |
| 端到端序列模型(3 种子集成,w_to=0.3) | 1.769 | 0.093 | 52.36 | 1.653 | 0.642 |

demo 模型 IC 为负的原因:全局池化 z-score 作用于非平稳的价格水平,加上 MSE 拟合原始收益,模型学到了强反转市场里错误的方向。取负后指标精确镜像。

## 当前提交基线

| 版本 | 公榜 | ic_mean | ic_ir | sharpe | stress | turnover |
| --- | --- | --- | --- | --- | --- | --- |
| v1 | 0.57069 | 0.0908 | 1.5646 | 42.877 | 1.5118 | 0.5947 |
| v2 | 0.59425 | 0.0937 | 1.6114 | 43.238 | 1.5730 | 0.6025 |
| v3 | 0.62471 | 0.0954 | 1.6547 | 46.318 | 1.5743 | 0.6091 |
| v5 bagging（重提 `751fe86a`） | 0.66313 | 0.0954 | 1.6292 | 45.603 | 1.5830 | 0.5861 |
| patchtst 8/8（`01775c00`） | 0.59848 | 0.0919 | 1.6867 | 42.047 | 1.5139 | 0.6009 |
| patchtst 2/2（`46819f86`） | 0.63384 | 0.0943 | 1.6264 | 44.322 | 1.5679 | 0.6027 |
| v3+patchtst rank 集成（`839ddd96`） | 0.66061 | 0.0964 | 1.6517 | 45.934 | 1.5830 | 0.6051 |

v5 重提 `751fe86a` 公榜 0.66313，是当前最好的一笔；上一笔 `a7168c25` 的超时确属平台问题。集成 `839ddd96` 0.66061 紧随其后。patchtst 切细 patch（2/2 对 8/8）从 0.598 涨到 0.634。本地换手代理依旧与平台实测对不上序（本地 0.21 的集成平台换手 0.605，高于本地 0.62 的 v5 的 0.586）。公榜分数按全体提交百分位重算，历史分数会小幅漂移。
