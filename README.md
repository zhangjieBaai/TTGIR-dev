# TTGIR-Level Post-Optimization

## 按 GPU 查看实验

- [H100 实验记录](H100/README.md) · [加速比与基线来源](H100/TTGIR-H100-sources.csv) · [E1–E16 汇总表](H100/TTGIR-E1-E16-summary.csv) · [同源比较](H100/same_parent.csv) · [K3 同源比较](H100/k3_same_parent.csv)
- [H20 实验目录](H20/README.md) · [加速比与基线来源](H20/TTGIR-H20-sources.csv) · [FLA KDA H/O 融合内核，5 组形状几何平均加速 1.132×](H20/e16_fla/README.md) · [公开算子 TTGIR 优化与消融](H20/ops/README.md)

原有实验及复现脚本已移至 `H100/`。从仓库根目录执行 `cd H100` 后，可用 `python summarize.py`、`python same_parent.py` 和 `python summarize_k3.py` 离线重建对应的结果表。

## 后续实验与汇报要求

1. **优先使用公开仓库的高性能 Triton 基线。** 记录仓库、提交、源码入口和调优配置。自定义算子用于解释优化机制，单列结果。候选见[公开基线清单](public_baselines/README.md)。
2. **每个算子覆盖多组 shape。** 优先采用上游默认 benchmark，在测量前列出测试集，按需补充有代表性的规模和边界。FLA KDA 优先覆盖[上游的 6 组常规 benchmark](H100/e16_fla/kda_shapes.csv)。K=256 会走其他计算路径，需核对实际调用的内核。
3. **按 shape 做同源比较。** 先调优原始 Triton，冻结该配置生成的 TTGIR，再做改写。保持输入、精度和启动配置一致。每组加速比为原始 Triton 耗时除以改写后耗时。
4. **主结果报告每个算子的几何平均加速比。** 同一优化方法下，先合并每个 shape 的重复配对测量，再对所有有效 shape 等权计算 `exp(mean(log(speedup)))`。纳入持平和减速的结果，最佳单点仅作补充。单个 kernel 与完整算子分别汇总。
5. **给出覆盖率和明细。** 列出计划数、有效数、各 shape 的原始耗时、改写耗时、加速比和正确性。对未测、失败或不适用的 shape 注明原因，缺失值不计为 1×。历史探索结果保留原比较口径。
