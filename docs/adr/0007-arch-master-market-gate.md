# 时序编码器加 master 开关：市场门控 + 票间 attention

## Context

MASTER（AAAI 2024，SJTU）在 `[股票, bar, 特征]` 上依次做三件事：用市场状态向量给特征门控，票内时序 attention，再在同一时刻让整个股票池互相 attention，最后用末步向量做 query 聚合。本仓库的一个截面就是整个股票池，正好能喂满票间 attention。

官方用指数行情构造市场状态（CSI300/500/800 的点位与成交额的 5/10/20/30/60 日均值和标准差）。这里没有指数表，而且特征在每个 bar 上做了横截面标准化，截面均值恒为 0，市场层面信息被抹掉。市场向量只能在标准化之前取。

## Decision

`config.json` 的 `arch` 新增 `master`，实现见 `MasterModel`：

- 市场向量 m 取 `MARKET_FEATURES` 这些特征在同一 bar 上的**截面均值**，在 `_normalize_block` 之前算，由 `build_tensor` 作为第四个返回值一并给出。门控只用窗口最后一步的 m。
- 门控是官方那一份：`alpha = F * softmax(W m / gate_beta)`，`x = alpha * x`，只作用在输入特征上；没有 m 时退化成恒等缩放。
- 票内 `nlayers` 层，票间 `cross_layers` 层，两者共用 `d_model`/`nhead`/`dropout`；票间 attention 把时间轴并进 batch，用融合 kernel 不落显式 `[股票, 股票]` 矩阵。`cross_layers=0` 是去掉票间 attention 的消融。
- 聚合用固定正弦位置编码与末步 query 的 attention pooling，与原作一致；`pool` 键对 master 不生效。
- `arch=master` 时 `features` 里至少有一个 `MARKET_FEATURES`，`validate_config` 直接拒绝不满足的 config。

`SeqModel` / `PatchTSTModel` 的 `forward` 也接受 m 并忽略，这样集成分支不用按 arch 分叉。

## Consequences

一份数据可以横向 A/B 三种结构，差异只在 config 与 checkpoint 里的 arch 字段。市场向量让 `build_tensor` 多返回一个 `[bar, 市场特征]` 矩阵，训练和推理共用同一条通路，不引入新的数据源或外部表。截面均值是市场指数的等权代理，与官方用市值加权指数不同，门控学到的特征偏好会跟着变。
