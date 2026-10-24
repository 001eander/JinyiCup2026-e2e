# 2026-10-24 DualTimesField（未提交）

将 [WisdomTogether/DualTimesField](https://github.com/WisdomTogether/DualTimesField) 的 CTF 连续趋势场与 DGF 门控 Gabor 事件场改为监督式截面编码器，见 [ADR-0008](../adr/0008-dualtimesfield-supervised-encoder.md)。保留可学习 Fourier 频率、低通趋势、上下文振幅/门控和尺度退火；不做原论文的重建预训练，仍用现有 IC/MSE/换手损失。`configs/experiments/config.dualtimesfield.json` 与 `ep20sm` 使用相同 84 特征、8 根 bar、20 epoch、5 种子，专参为 16 频率、16 原子、freq_cutoff 10、sigma_base 0.05；单模型 213,349 参数。历史 config hash、commit 和完整训练区间未记录。

| 变体 | val_ic | val_ir | turnover |
| --- | --- | --- | --- |
| DualTimesField seed 0 SWA | 0.1043 | 1.333 | 0.2169 |
| DualTimesField seed 1 SWA | 0.1043 | 1.322 | 0.2049 |
| DualTimesField seed 2 SWA | 0.1011 | 1.270 | 0.2178 |
| DualTimesField seed 3 SWA | 0.1031 | 1.290 | 0.2090 |
| DualTimesField seed 4 SWA | 0.1018 | 1.252 | 0.2098 |
| DualTimesField 5 种子 rank 集成 | 0.1054 | 1.320 | 0.2160 |
| 参照：ep20sm | 0.1080 | 1.307 | 0.2120 |

精确集成指标为 val_ic 0.1054373318、val_ir 1.3202886031、turnover 0.2159654771（训练 280 截面口径）。相对 `ep20sm`，IC 低 0.00256，IR 高 0.013，换手高 0.00397，没有净优势；首轮不进入集成、不消耗公榜提交，submission id 不适用。

云端训练与推理均 `EXIT=0`，峰值 RSS 7.72 GiB。产物为 `artifacts/dualtimesfield_model.json` 和 `artifacts/dualtimesfield_factor_val.csv`；checkpoint 独立重载成功，含 5 个模型。推理输出 288 截面、288,000 行，重复键 0、inf 0、缺失率 0。该次历史实验记录本地完整测试 87 项通过，默认提交包未替换。
