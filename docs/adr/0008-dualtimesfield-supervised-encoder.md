# DualTimesField 作为监督式截面预测编码器

## Context

DualTimesField 原工作面向时间序列重建与不规则插值，以带限连续趋势场（CTF）和门控 Gabor 离散事件场（DGF）分解序列。比赛输入是规则采样的 30 分钟股票窗口，目标是未来收益截面排序，不能直接沿用原工作的逐序列重建训练与插值预测接口。模型实现需纳入统一的 checkpoint 和推理路径；当前代码可放入 `jinyicup/` 模块化提交包，提交规则见 ADR-0009。

## Decision

将 CTF+DGF 内联为 `dualtimesfield` 时序编码器。每只股票的多特征窗口沿时间轴构造归一化等距坐标，双场输出经现有 mean/attn 池化和预测 head 得到截面因子，训练仍使用 IC、MSE 与换手损失，不增加重建预训练或辅助重建目标。保留可学习 Fourier 频率、低通趋势路径、上下文条件 Gabor 振幅与门控、尺度的 warmup/cosine 退火。

退火 epoch 是持久化 buffer，训练每个 epoch 更新，随 best/SWA 状态和 checkpoint 保存，确保重新加载后的推理与训练时一致。实验配置以 `ep20sm` 为对照，仅改变编码器及其专有参数，产物写入独立路径，不替换默认提交包。

## Consequences

该适配检验的是双场分解对监督式截面预测的价值，不是原论文重建或插值结果的复现。短而规则的 8 根 bar 窗口不能发挥连续时间查询和不规则采样优势；若本地 IC/IR 没有竞争力，就不进入集成或消耗公榜提交次数。新 arch 的 checkpoint 只能由包含该实现的代码加载，旧 checkpoint 的缺省 transformer 行为不变。

上游来源：`WisdomTogether/DualTimesField`，README 标注 MIT License。

## Status

accepted
