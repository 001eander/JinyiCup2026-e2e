# 实验与提交索引

这里只保留指标口径、当前结论和专页链接。单次实验的完整记录放 `docs/experiments/`，公榜提交流水放 [`docs/submissions.md`](submissions.md)；运行 JSON 是实验参数与结果的依据。

## 指标口径

- 术语定义见根目录 [`GLOSSARY.md`](../GLOSSARY.md)，平台评分规则（五项各 20%、百分位计分）见 [BigQuant 比赛参考](../.agents/skills/bigquant-aistudio/references/jinyi-cup-2026.md)。
- 公榜区间为 2022-01-01 至 2022-03-01 23:59:59，共 288 个截面；公榜分数会随全体提交百分位重算而漂移。
- 本地训练验证通常为 280 个截面，因子 CSV 复盘使用 288 个截面。原始 IC、代理风格中性化 IC、`jyc_eval` 与平台实测不可混为同一口径。
- 本地换手代理与平台实测可能连排序都不一致；`jyc_eval` 的 IC_IR 也曾系统高于平台，最终候选须以平台结果验证。

## 当前最佳

私榜已公布，最终成绩：账号「今天晚上吃显卡」混合榜 **第 18 / 57**，用于评分的模型是勾选的 `4a3c4eab`（ens5 25 模型 + `smooth_w=0.2`，私榜 0.49383、公榜 0.67564）。

公榜历史最高为 **0.71843**：`ep20+wto06+fine+tcn` 20 模型 + `smooth_w=0.2`，submission id `03e3a78d`，commit 未记录；该提交未被选为私榜最终模型。完整指标与最终成绩见 [`docs/submissions.md`](submissions.md)。

## 近期候选

- `ens5` 25 模型（`ens4+m1`，92 特征）+ `smooth_w=0.2`：submission id `4a3c4eab`，公榜 0.67564、**私榜 0.49383（最终评分模型）**；m1 成员在平台上没有净增益（IC/换手微差抵消了 IR 微升）。
- DualTimesField 5 种子：本地 IC 低于 `ep20sm`，IR 略高且换手更高，首轮不进入集成、不提交公榜。详见 [2026-10-24 DualTimesField](experiments/2026-10-24-dualtimesfield.md)。
- 模块化提交包：仅结构重构，未重训、未公榜；96 项真实依赖测试和干净目录合成推理已通过。详见 [2026-10-24 modular refactor](experiments/2026-10-24-modular-refactor.md)。

## 跨实验结论

- 单一配方大多收敛于本地 IC 0.105–0.108；骨架、容量、种子数、窗口、训练区间和时刻特征趋于饱和，20 epoch 仅带来微升。
- 推理轻平滑以 `smooth_w=0.2` 最优；0.25、0.35 均回落。换手百分位的边际收益可大于少量 IC 损失。
- `patchtst`、`tcn` 等架构集成曾带来微升，但 FTT、MASTER、TSMixer、iTransformer、resid 与 MASTER 混合方向均未形成可用增益。
- 代理风格中性化会显著降低 IC；模型可从残差标签重建风格暴露，标签残差化不是有效的中性化替代。
- 提交时按 [`docs/submission-files.md`](submission-files.md) 全选多文件包，并做 clean import；平台只加载 checkpoint 推理，不会重训。
- 最终名次按私榜定：私榜相对公榜普遍走弱，本账号私榜 0.49383 vs 公榜最高的 0.71843，靠勾选稳健的 `4a3c4eab` 拿到综合第 18；私榜只公布一次，选择截止后无法更改。

## 实验专页

- [早期因子基线](experiments/early-baselines.md)
- [2026-10-22~23 架构与配方扫描](experiments/2026-10-22-23-architecture-recipe-scan.md)
- [2026-10-22 因子混合筛选与历史实验复盘](experiments/2026-10-22-factor-mixing-retrospective.md)
- [MASTER](experiments/master.md)
- [2026-10-24 DualTimesField](experiments/2026-10-24-dualtimesfield.md)
- [2026-10-24 模块化提交包结构重构](experiments/2026-10-24-modular-refactor.md)
- 新实验使用 [`_template.md`](experiments/_template.md)。
