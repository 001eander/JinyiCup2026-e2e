# 时序编码器加 arch 开关，PatchTST 通道混合变体作为候选

## Context

基线 `SeqModel` 每根 30 分钟 bar 一个 token，窗口只有 8 根（一天）。8 个 token 上 attention 的容量用不满，时序感受野也只有一天，多日上下文全靠手工特征显式带进来。PatchTST 的 patching 适合更长的窗口，但原作的 channel-independent 在这里放不下：一个训练 step 是 ksec x 约 999 只股票，再乘 86 个特征通道，激活显存超出一个数量级，而且特征间交互由横截面标准化后的联合编码承载，不该丢掉。

## Decision

`config.json` 加 `arch` 键（`transformer` / `patchtst`，缺省 `transformer`），`build_model` 按它造模型，checkpoint 的每个模型 cfg 带 `arch`，加载时按 arch 分发。PatchTST 变体只换嵌入粒度：沿时间轴按 `patch_len`/`patch_stride` 切 patch，每个 patch 拍平后线性嵌入成一个 token，之后的 encoder、pool、cross-attention、head 与基线完全一致。实验配置用 `seq_len=40`（约 5 天）、`patch_len=8`、`patch_stride=8`，共 5 个 token。

## Consequences

同一份代码可以对两种结构做 A/B，切结构只改 config。checkpoint 因此必须带 arch 才能正确重建；旧 checkpoint 没有 arch 键，一律按 transformer 处理。改 config 后旧 checkpoint 的 config_hash 对不上，必须重训，这与 ADR-0003 的约定一致。

## Status

accepted
