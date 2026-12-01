# 进益资本杯 2026 端到端赛道

一个提交的完整生命周期：平台注入 `datasources`，由 bar 构造特征张量，训练出 checkpoint，再产出因子表。这个仓库只服务这一个上下文。

## 数据

**bar**：
一根 K 线。30 分钟 bar 的结束时刻是 09:25、10:00、10:30 直到 15:00，09:25 那根是集合竞价。
_Avoid_: K 线、蜡烛、candle

**section**：
一个截面时点。每个交易日 8 个（09:30 到 14:30），既是样本单位，也是评分的时间粒度。
_Avoid_: 时间点、采样点、timestamp

**pool**：
比赛股票池，中证 1000 历史成分股，每个 section 约 999 只。
_Avoid_: universe、标的、股票列表

**datasources**：
平台在运行时注入的逻辑数据源映射，键是 `bar1m`、`bar5m`、`bar15m`、`bar30m` 与股票池，值是物理表名。包内唯一的行情来源。
_Avoid_: 数据源配置、表名列表

**开发容器表**：
42 列全字段表，有 `instrument`、`pre_close` 和 5 档盘口，只在 AIStudio 容器里用于训练。

**评测表**：
平台注入的表，结构与开发容器表相同，物理表名随公榜私榜切换。

**本地裁剪表**：
28 列的下载表，只有 `instrument_id`、3 档盘口，价格以分为单位。已不再支持。
_Avoid_: e2e 表、e2e 裁剪表、reduced 表

## 模型

**feature tensor**：
形状为 `[section, 股票, 特征]` 的三维 float32 数组，训练和推理的输入。
_Avoid_: X、特征矩阵

**checkpoint**：
训练产物，包含全部权重和训练时那份 config 的快照。
_Avoid_: 权重文件、模型文件

**config**：
超参的唯一来源，包括模型结构、训练循环、随机种子、区间和特征清单。
_Avoid_: 参数文件、hp、超参字典

**market vector**：
每个 bar 上 `MARKET_FEATURES` 的股票截面均值，取横截面标准化之前的原始值。MASTER 的门控输入。
_Avoid_: 市场因子、指数特征

## 评分

**rank IC**：
逐 section 计算预测值与标签的 Spearman 相关，再取均值。每个 section 只取两边都有限的股票，少于 50 只的 section 跳过。日志里的 `IC` 是它的简写。
_Avoid_: 相关系数、spearman

**公榜 / 私榜分数**：
平台对一份因子表按五项指标各 20% 的百分位合成的复合分（越高越好），分别用公开区间（2022-01-01~03-01）和保密区间计算。公榜会随全体提交重算而小幅漂移，私榜只公布一次、用于定最终名次。
_Avoid_: 榜单分、总分

**综合排名**：
私榜公布后混合榜（同时列公榜、私榜）上的最终名次，是奖项依据。以私榜分数为主排序；本账号「今天晚上吃显卡」最终第 18。
_Avoid_: 榜单名次、最终名次

**IC_IR**：
rank IC 的均值除以它的总体标准差，衡量预测能力的稳定性。模型选择只看这个数；日志里的 `IR` 是它的简写。
_Avoid_: 信息比率

**turnover**：
相邻 section 之间横截面百分位排名的平均绝对变化，只统计两行都有限的股票。平台评分里越低越好；训练时只记录，从不用于选择 epoch。
_Avoid_: 换手率

**factor**：
提交表的分数列名。规则页写的是 `score`，实测平台按 `factor` 处理。

## 实验与提交

**实验记录**：
一次训练、推理或结构迭代的专页，位于 `docs/experiments/`。以运行 JSON 为依据，记录 config/hash、commit、区间、种子、产物、各口径指标、结论和下一步；`docs/note.md` 只索引，不代替专页。
_Avoid_: 把所有实验流水重新堆进 note

**submission id**：
平台为一次代码提交生成的标识。提交流水必须单独登记，不能与代码 commit 混用；历史未记录时明确写“未记录”。
_Avoid_: 提交哈希（与 commit 混淆时）

**commit**：
实验或提交对应代码的 Git 版本标识。与 submission id 分栏记录，不能根据短哈希、版本名或提交结果猜测。

**提交包**：
平台一次提交所勾选的完整文件集合。当前由 `jinyicup/` 的 12 个模块和根目录 `submission_main.py`、`e2e_predict.ipynb`、`transformer_model.json`、`config.json` 组成，共 16 个文件；固定清单见 `docs/submission-files.md`。
_Avoid_: 四文件包、单 Python 模块（旧方案）
