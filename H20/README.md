# H20 实验

[E16 · FLA KDA H/O 融合内核](e16_fla/README.md) 在 5 组适用形状上相对调优后的原始 Triton 获得 **1.132×** 几何平均加速。见[逐形状结果](e16_fla/shapes.csv)。

[公开算子优化实验](ops/README.md)覆盖 6 个仓库的 13 个 JIT 入口，共 89 组。Mamba-2 Chunk State 在 5 组完整分块和 6 组扩展形状上分别达到 **1.137×** 和 **1.170×**。优先看[独立复测](ops/headline.csv)和[逐形状复测](ops/confirmation.csv)，再对照[初筛与消融](ops/summary.csv)和[新增形状](ops/extension_summary.csv)。各表记录单个前向内核。

[Chunk State 流水线第二轮](ops/pipeline/README.md)在上述 11 组形状上相对上一轮再加速 **1.052×**，相对调优原版为 **1.215×**。见[按形状选择的改写入口](ops/pipeline/policy.py)和[复测数据](ops/pipeline/confirmed.csv)。

复测已有实验时，沿用 [H100](../H100/README.md) 的实验编号和子目录名，方便按算子和 shape 对照。将 H20 的调优配置、冻结 IR、原始计时和汇总表保存在本目录下。部分脚本按自身位置写入结果，运行前请确认输出路径。

实验设计和汇报口径见[仓库首页](../README.md#后续实验与汇报要求)。
