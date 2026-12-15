# E14 · TTGIR-Level Post-Optimization ｜ K3 的 RH 对角读取

把已经调优的 `_cube_rh_suffix` 移植版保留为父内核，在它的 TTGIR 中把“读入 4096 个数再 gather”改成“按对角索引读 128 个数”。H100 上两轮配对加速为 **1.107× 和 1.098×**，每轮 15 组都更快，完整 suffix 和更新后的 STATE 均与父内核逐元素相等。

**标准 Triton 能复现这次优化。** 同参数下写 `tl.load(RH + base + diagonal)` 得到的 SASS 指令字与改写版本完全相同。给直读源码单独调参后，它的耗时还低约 4%。这项结果支持把该模式做成编译器自动优化，也说明加速来自消除冗余读取，不能作为 TTGIR 独有表达能力的证据。

## 测的是哪一段

- [原函数](../../../triton_version/src/kda_triton/_kernels/finalize.py#L294) 第 294–309 行，调用在第 515 行，RH 对应实参 LOCAL。[原始动态 MLIR](../../../triton_version/src/kda_triton/_ir/dynamic/input.mlir#L2647) 在第 2647 行起按每个 slot 8192 个 FP32 元素计算偏移，读入连续的 128×32 矩阵，第 2664 行调用 `@gather_1d_float`，随后乘指数并进入四轮循环。原 MLIR 带有昇腾指令和地址空间，用于核对数据流。实验使用 [H100 移植代码](k3.py) 生成 CUDA TTGIR。
- 独立处理 512 个填满 64 行的 slot。K 为 BF16，G、RH、STATE 和输出均为 FP32。K、G、STATE 每个 slot 为 64×128。RH 按原始跨度保留 8192 个元素，前半段视为 4×32×32，后半段填 NaN。K 和 G 的起始行按连续的 64 行块分配。保留四轮各 16 行的归约顺序，STATE 原地写回，原函数返回的 128 维 suffix 额外写到 Y。未测尾块、完整 K3、跨核同步或端到端训练。
- 对每个通道 `d`，令 `last = G[63,d]`、`i = d // 32 * 1024 + d % 32 * 33`。下式省略 slot，`2**x` 在内核里仍用原式 `tl.exp(x * ln(2))` 实现。

```text
STATE_new[t,d] = STATE_old[t,d] * 2**(last - G[t,d])
Y[d] = RH[i] * 2**last + sum(K[t,d] * STATE_new[t,d] for t in 0..63)
```

## 改写范围和机器码

[patch.py](patch.py) 在 [父 TTGIR](parent.ttgir) 里找到 RH 基址与唯一的 gather，检查加载、reshape 和 gather 之间的 SSA 依赖。复用已有的 `%diagonal_14` 与结果布局 `#blocked3`，用 `tt.splat`、`tt.addptr` 和一条 128 元素的 `tt.load` 生成原结果 `%v_26`。保留其余使用者和后续运算。可查看 [完整差异](fold.diff) 和 [改写后的 TTGIR](narrow_2_2_2_128.ttgir)。

此处 RH 连续、只读、无别名，所有索引均在 0 到 4095 之间，整块数据只供 gather 使用，折叠不会改变计算所见的值。脚本针对这个固定函数和编译器版本，未实现通用的别名分析、带掩码或 volatile 读取处理。

| 编译产物 | 寄存器 / 线程 | 共享内存 / CTA | 静态 LDG | 静态 BAR | spill |
|---|---:|---:|---:|---:|---:|
| 原始源码与原样回放 | 123 | 16384 B | 57 | 35 | 0 |
| TTGIR 折叠与同参数直读源码 | 123 | 2048 B | 43 | 33 | 0 |
| 单独调优的直读源码 | 116 | 128 B | 23 | 2 | 0 |

[artifacts/](artifacts/) 保留 TTGIR、PTX、cubin 和反汇编。哈希覆盖 cuobjdump 输出中每条指令的编码字。以上 LDG、BAR 均为静态计数。每个 slot 在 RH 上需要读取的有效载荷从 16 KiB 降至 512 B，但相邻对角元素间隔 33 个 FP32，实际访存还受合并访问和缓存影响。这里没有测量 HBM 事务数。

## 配对结果

时间为每次调用处理全部 512 个 slot 的中位数，单位 µs。加速比取同组两臂耗时之比的中位数。95% 区间按组有放回抽样 10000 次，仅反映该轮内部波动。

| 种子 | 原始源码 | 原样回放 | TTGIR 折叠 | 同参数直读源码 | 调优直读源码 | A/A | 原始源码 ÷ 折叠 | 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 202 | 31.204 | 31.512 | 28.309 | 28.259 | 27.248 | 1.15% | 1.107× | 1.081–1.119 |
| 303 | 31.672 | 31.279 | 28.910 | 28.831 | 27.847 | 1.56% | 1.098× | 1.078–1.105 |

- 原样回放 ÷ 折叠为 1.113×、1.086×。同参数直读源码 ÷ 折叠为 0.997×、1.011×，两轮区间都覆盖 1。调优直读源码 ÷ 折叠为 0.963×、0.961×。
- A/A 取 `median(abs(源码 / 原样回放 - 1))`。两轮都通过项目阈值，A/A ≤ 2%，每轮至少 12/15 胜，且配对加速 ≥ `1 + max(3%, 2*A/A)`。
- CPU 独立参考以 FP64 的 `diagonal`、`exp2` 和 64 行求和计算，输入 K 先量化成 BF16。G 为随机负增量沿行的累积和。两轮中改写版本相对参考的最大绝对误差分别为 STATE 4.63e-7、6.04e-7，suffix 2.84e-6、3.56e-6。所有版本均通过 `rtol=3e-6`，STATE 的 `atol=2e-6`，suffix 的 `atol=1e-5`。调优直读版本由于分块不同，suffix 存在末位差异。数值检查在恢复输入后单次运行，覆盖所有 512×64×128 个 STATE 值及 512×128 个 suffix 值。

## 调参与复现

1. 使用种子 101，原始源码保留 gather，固定宽度 128，测试 warps ∈ {1,2,4,8,16,32} 与 (unroll, stages) ∈ {(1,1),(1,3),(2,2),(4,1)} 的 24 种组合。[原始调参记录](run_101.json) 中每组 5 个随机顺序样本，按中位数选出 2 warps、展开 2、stages 2。把该配置的 TTGIR 冻结，后续只改这一份。
2. [直读源码](strong.json) 单独测试宽度 {32,64,128}、warps {1,2,4,8}、展开 {1,4}、stages 1 共 24 种。优胜者为宽度 64、1 warp、展开 1，每个 slot 使用两个 CTA。两类搜索均先检查前 8 个 slot，再检查获胜配置的全部结果。所有候选均成功运行。
3. 种子 [202](run_202.json) 和 [303](run_303.json) 分进程复测，重新编译源码并断言 TTGIR 与冻结文件逐字节相同。每轮五臂随机排序 15 次，每臂每次采样 1600 次启动。使用 CUDA Graph 和 CUDA Event，每张图连续运行 16 次原地更新，图前恢复 STATE，恢复时间排除在事件窗口外。数据重复使用，结果反映此种热缓存和状态更新序列。共享节点 H100 80GB HBM3，驱动 580.126.20，Triton 3.6.0，PyTorch 2.11.0+cu130，复测时 PyTorch 峰值保留显存为 86 MiB。启动前设备 0 利用率在 21–22%，见 [gpu.csv](gpu.csv)。

离线复核已保存的结果和机器码哈希，无需 GPU。

```bash
cd /root/TTGIR-dev/H100/e14_k3_suffix
CUDA_VISIBLE_DEVICES='' python analyze.py
```

从头运行会重写调参记录和产物。复现时可先复制本目录，在副本内从头运行，以匹配 TTGIR 中的源文件绝对路径。需要可用的 H100 以及 PATH 中的 cuobjdump。下例假设已确认设备 0 空闲。

```bash
CUDA_VISIBLE_DEVICES='' python preflight.py
export CUDA_VISIBLE_DEVICES=0
python run.py 101
python run.py 202
python run.py 303
python analyze.py
```

[summary.json](summary.json) 由 [analyze.py](analyze.py) 从原始记录复算，含配对统计、置信区间和数值误差。原算法来源为 Tianjin University，见 [许可说明](LICENSE_FLA_NPU)。
