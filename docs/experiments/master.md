# MASTER（未提交）

MASTER（AAAI 2024，SJTU）按官方结构接入：市场门控、票内时序 attention、同时刻票间 attention、末步 query 聚合。市场向量取 9 个特征的截面均值（横截面标准化之前），见 [ADR-0007](../adr/0007-arch-master-market-gate.md)。`configs/experiments/config.master.json`：`seq_len=8`、`d_model=96`、票内 2 层、票间 2 层、`gate_beta=2`、5 种子，其余与 v5 相同。历史 config hash、commit、完整训练与验证区间未记录。

| 变体 | ic_mean | ic_ir | turnover |
| --- | --- | --- | --- |
| MASTER 5 种子 | 0.1035 | 1.200 | 0.199 |
| MASTER 2 种子，dropout 0.3、feat_drop 0.15、wd 3e-4 | 0.1015 | 1.201 | 0.206 |
| 去票间 attention（`cross_layers=0`，1 种子） | 0.0999 | 1.212 | 0.200 |
| 去市场门控（`gate_beta=1e6`，1 种子） | 0.1005 | 1.201 | 0.202 |
| 参照：patchtst 2/2 | 0.0943 | 1.626 | 0.603 |
| 参照：v3 | 0.0954 | 1.655 | 0.609 |

IC 比 patchtst 高 0.005 到 0.008，IC_IR 低 0.42。关掉市场门控或票间 attention 后指标都不变，说明差距来自骨架（末步 query 聚合）而非 MASTER 的两个特征模块。按仓库以 IR 选模型的口径没有竞争力，未提交，submission id 不适用。

2026-10-22 的因子 CSV 混合复盘也放弃了 MASTER 混合方向，见 [因子混合筛选与历史实验复盘](2026-10-22-factor-mixing-retrospective.md)。
