# 公开 Triton 算子基线候选

以下候选来自 7 个开源项目。每个入口已在固定提交的 Python 源文件中检查函数名和 `@triton.jit` 装饰器。源码链接指向定义行。[CSV](baselines.csv) 包含完整提交、源文件 SHA-256 和可用的输入参考。排序按本项目的实验优先级。H20 上已测试的内核和配置见[实验记录](../H20/ops/README.md)和[源码选型](../H20/ops/selection.csv)。

## 如何选取首轮输入

- [FLA KDA](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/tests/ops/test_kda.py#L680) 有 K=V=128、chunk=64 的用例。可先测 BF16、B=2、T=1024、H=2、HV=8，再测尾块。先确认该组参数进入目标内核。完整反向调度可能根据硬件、形状和 safe_gate 切换实现。
- [Gated Delta Rule](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gdn_fwd_h/operator.py) 可从 B=1、H=6、T=2048、chunk=64、d_head=256、expand_v=2 开始。
- [Mamba-2 Chunk Scan](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/mamba2_chunk_scan/operator.py) 可从 B=1、H=64、T=2048、chunk=256、d_head=64、d_state=128、groups=1 开始。
- [Meta TritonBench](https://github.com/meta-pytorch/tritonbench) 提供输入和多实现对比。表中的同类输入链接用于选形状，需核对数据类型、掩码、精度、布局和 provider，不保证运行时调用相同内核。

## 同源测量

先跑上游测试和源码调优，记录实际选中的后端、函数、配置、输入、grid、精度、临时空间和编译器版本。保存其 TTGIR、原样回放与改写产物。分别验证数值、原样回放的机器码和配对耗时。加速比取同一组中原版 Triton 时间除以改写后时间。若整算子由多次 launch 构成，分别记录目标 kernel 与完整算子。不同提交和工具链需重新冻结。

## 首轮

| 算子 | 上游源码 | 考察点 | 输入或测试 |
|---|---|---|---|
| KDA WY backward | [fla-org/flash-linear-attention · `chunk_kda_bwd_kernel_wy_dqkg`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_bwd_wy.py#L66) | H 和 dH 参与多个 dot 和归约，检查转置及共享内存复用 | [FLA 完整算子正确性测试](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/tests/ops/test_kda.py#L695) |
| KDA state + output | [fla-org/flash-linear-attention · `chunk_kda_fwd_kernel_h_o`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_fwd_h.py#L53) | 状态矩阵供两次 dot 使用，检查循环内布局转换和寄存器寿命 | [FLA 完整算子正确性测试](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/tests/ops/test_kda.py#L695) |
| Gated Delta Rule state | [fla-org/flash-linear-attention · `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/common/chunk_delta_h.py#L64) | 循环中状态更新和下个分块的预取 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gdn_fwd_h/operator.py) |
| Mamba-2 chunk scan | [state-spaces/mamba · `_chunk_scan_fwd_kernel`](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_scan.py#L49) | 跨块和块内两段矩阵乘法，检查累加器布局及加载等待 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/mamba2_chunk_scan/operator.py) |
| Fused Attention forward | [triton-lang/triton · `_attn_fwd`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/06-fused-attention.py#L177) | QK、在线 softmax、PV 间的布局转换和预取 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/flash_attention/operator.py) |
| Fused MoE | [vllm-project/vllm · `fused_moe_kernel`](https://github.com/vllm-project/vllm/blob/a3bcabec712c1d59a32553ccc94ceceab432105e/vllm/model_executor/layers/fused_moe/fused_moe.py#L333) | 专家路由后的不连续读取和矩阵写回，固定路由和量化选项 | — |
| Persistent GEMM | [triton-lang/triton · `matmul_kernel_persistent`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/09-persistent-matmul.py#L296) | 跨 tile 流水和累加器写回 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gemm/operator.py) |

## 扩展

| 算子 | 上游源码 | 考察点 | 输入或测试 |
|---|---|---|---|
| KDA intra backward | [fla-org/flash-linear-attention · `chunk_kda_bwd_kernel_intra`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_bwd_intra.py#L38) | 块内多次 dot 的共享内存分配与复用 | [FLA 完整算子正确性测试](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/tests/ops/test_kda.py#L695) |
| KDA WY forward | [fla-org/flash-linear-attention · `chunk_kda_fwd_kernel_wy`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_fwd_wy.py#L60) | 重复使用矩阵操作数和片上转发 | [FLA 完整算子正确性测试](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/tests/ops/test_kda.py#L695) |
| Gated Delta Rule backward | [fla-org/flash-linear-attention · `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/common/chunk_delta_h.py#L363) | 反向扫描时的寄存器压力和共享内存寿命 | — |
| Mamba-2 chunk state | [state-spaces/mamba · `_chunk_state_fwd_kernel`](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_state.py#L192) | 分块状态更新、向量化和矩阵乘法输入布局 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/mamba2_chunk_state/operator.py) |
| Unified Attention | [vllm-project/vllm · `kernel_unified_attention`](https://github.com/vllm-project/vllm/blob/a3bcabec712c1d59a32553ccc94ceceab432105e/vllm/v1/attention/ops/triton_unified_attention.py#L296) | 固定 KV 缓存布局和具体分支，检查 K、V 加载与计算重叠 | — |
| Fused Attention backward | [triton-lang/triton · `_attn_bwd`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/06-fused-attention.py#L367) | 反向矩阵乘法与局部转置 | [同文件测试或性能示例](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/06-fused-attention.py) |
| Grouped GEMM | [triton-lang/triton · `grouped_matmul_kernel`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/08-grouped-gemm.py#L94) | 非均匀矩阵组的加载、调度与写回 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/grouped_gemm/operator.py) |
| Persistent TMA GEMM | [triton-lang/triton · `matmul_kernel_tma_persistent`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/09-persistent-matmul.py#L398) | 描述符搬运与等待，单独冻结 TMA 分支 | [同文件测试或性能示例](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/09-persistent-matmul.py) |
| Cross Entropy | [linkedin/Liger-Kernel · `liger_cross_entropy_kernel`](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py#L32) | 大词表分块规约，检查重复读取与寄存器开销 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/cross_entropy/operator.py) |

## 基础对照

| 算子 | 上游源码 | 考察点 | 输入或测试 |
|---|---|---|---|
| GEMM | [triton-lang/triton · `matmul_kernel`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/03-matrix-multiplication.py#L238) | MMA 结果写回前的布局转换 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/gemm/operator.py) |
| Softmax | [triton-lang/triton · `softmax_kernel`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/02-fused-softmax.py#L85) | 行规约的线程映射和跨 warp 同步 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/softmax/operator.py) |
| LayerNorm | [triton-lang/triton · `_layer_norm_fwd_fused`](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/05-layer-norm.py#L49) | 多次扫描的加载复用 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/layer_norm/operator.py) |
| LayerNorm one-pass | [Dao-AILab/flash-attention · `_layer_norm_fwd_1pass_kernel`](https://github.com/Dao-AILab/flash-attention/blob/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0/flash_attn/ops/triton/layer_norm.py#L174) | 对照单次扫描，记录 residual、dropout 等开关 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/layer_norm/operator.py) |
| RMSNorm | [linkedin/Liger-Kernel · `_rms_norm_forward_kernel`](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py#L68) | 行归约、向量化和仿射变换 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/rms_norm/operator.py) |
| SwiGLU | [linkedin/Liger-Kernel · `_swiglu_forward_kernel`](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py#L58) | 内存带宽和向量化写回 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/swiglu/operator.py) |
| RoPE | [Dao-AILab/flash-attention · `rotary_kernel`](https://github.com/Dao-AILab/flash-attention/blob/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0/flash_attn/ops/triton/rotary.py#L13) | 旋转配对和加载布局，固定 interleaved 选项 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/rope/operator.py) |
| RoPE (Liger) | [linkedin/Liger-Kernel · `_triton_rope`](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rope.py#L7) | Q 和 K 的访问布局，固定相同旋转定义 | [TritonBench 同类输入参考](https://github.com/meta-pytorch/tritonbench/blob/8ecb9aaa4c5c2cfd96d44a865377b52acac9969a/tritonbench/operators/rope/operator.py) |

## SGLang 补充候选

| 算子 | 固定版本入口 | 研究方向 |
|---|---|---|
| QK RMSNorm + RoPE + Gate | [`_fused_qk_rmsnorm_rope_gate_kernel`](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py#L21) | 位置缓存预取和 program ID 重排 |
| Decode attention merge | [`_fwd_kernel_stage2`](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/attention/decode_attention.py#L1037) | 分片合并与跨轮预取 |
| SSD chunk BMM | [`_bmm_chunk_fwd_kernel`](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/mamba/triton_ops/ssd_bmm.py#L81) | 流水线和小 K 特化 |
| SSD state passing | [`_state_passing_fwd_kernel`](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/mamba/triton_ops/ssd_state_passing.py#L34) | 跨块递推与循环展开 |
