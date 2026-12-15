# H20 上的公开 Triton 内核优化

**[Chunk State 流水线第二轮](pipeline/README.md)** 在 11 组已有形状上，相对第一轮再加速 **1.052×**，相对调优原版为 **1.215×**。另测 5 组新形状，统一延后等待相对第一轮为 1.034×。下文保留第一轮的基线与消融。

**第一轮的 Mamba-2 Chunk State 优化裁剪了短循环流水线。** 在 5 组完整分块上，相对逐形状调优的原版快 **1.137×**，相对把形状和步长写成编译期常量、重新调参的版本快 **1.120×**。和进一步去掉掩码并重新调参的两种源码实现相比，仍快 **1.102×**。5 组在两种测量条件下都通过了稳定性门槛。先看[这组改写](state/2x4096x32x4x64x128x256/selected.diff)、[改写代码](drain.py)和[逐形状时间](confirmation.csv)。

[复现与校验](REPRODUCE.md) · [上游链接与哈希](sources.json) · [原版配置](selection.csv) · [所有初筛和消融](summary.csv) · [独立复测](headline.csv) · [扩展实验](extension_summary.csv)

## 独立复测

第一批测了 11 个内核、57 组内核与形状组合。从初筛结果中为 9 个内核各选定[一种方法](choices.json)，用新输入和新计时顺序复测 46 组。所有倍数均为相应基线耗时除以改写耗时，包含持平和减速。每一行按该内核全部形状等权计算几何平均。这里只测前向单个 kernel，使用自选形状和合成输入，未测模型吞吐、整套上游算子或跨卡速度。

| 内核 | 通过 / 有效 / 计划 | 原版连续运行 | 原版单次运行¹ | 常量化后重调² | 同配置源码改写³ | 连续运行范围 |
|---|---:|---:|---:|---:|---:|---:|
| [Mamba-2 Chunk State](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_state.py#L192) | 5 / 5 / 5 | 1.137× | 1.115× | 1.120× | 1.117× | 1.051–1.214× |
| [SGLang SSD State Passing](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/mamba/triton_ops/ssd_state_passing.py#L34) | 3 / 5 / 5 | 1.243× | 1.188× | 1.194× | 0.978× | 0.913–1.942× |
| [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py#L68) | 6 / 6 / 6 | 1.101× | 1.091× | 1.027× | 1.001× | 1.042–1.214× |
| [FLA Gated Delta Rule State](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/common/chunk_delta_h.py#L64) | 5 / 5 / 5 | 1.067× | 1.052× | 1.037× | — | 1.035–1.088× |
| [FLA KDA WY](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_fwd_wy.py#L60) | 4 / 5 / 5 | 1.068× | 1.064× | 1.023× | — | 1.028–1.115× |
| [SGLang QK RMSNorm + RoPE + Gate](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py#L21) | 3 / 5 / 5 | 1.038× | 1.041× | 1.025× | — | 1.002–1.061× |
| [SGLang SSD Chunk BMM](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/mamba/triton_ops/ssd_bmm.py#L81) | 3 / 5 / 5 | 1.074× | 1.023× | 1.006× | 1.221× | 1.014–1.260× |
| [Mamba-2 Chunk Scan](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_scan.py#L49) | 5 / 5 / 5 | 1.069× | 1.065× | 1.002× | — | 1.048–1.099× |
| [SGLang Decode Attention Merge](https://github.com/sgl-project/sglang/blob/d9f0c00121c05a8c5cf04fa354e5ab0fc02db6a9/python/sglang/kernels/ops/attention/decode_attention.py#L1037) | 2 / 5 / 5 | 1.034× | 1.004× | 1.001× | — | 0.946–1.116× |

1. 单次运行前写入 192 MiB 缓冲区，写入不计时。该操作用于改变缓存状态，不能保证完全清空 L2。其他各列均为连续运行。通过数按连续运行相对原版判定。
2. [源码常量化](source_control.py)将运行时 i32 参数固定，RMSNorm 还固定 offset。按相同候选空间重新调优，允许不同分块。所有基线分别配对测量，调优本身有噪声。同行两个源码对照谁更快要看实测数据。
3. [源码改写](rivals.py)在相同分块下测试去掩码加静态展开、分组读取或 BF16 加乘。横线表示没做该对照。教程 LayerNorm 和 FlashAttention 单遍 LayerNorm 在扩展实验中另列。

## 哪些改写值得保留

### 1. 短归约的流水线收尾

[drain.py](drain.py) 识别单个 `scf.for`，把同一轮的独立异步拷贝合并提交。展开已知的短归约后，删除前导和尾部超过有效步数的拷贝与提交。在第 i 轮等待时，仍可在途的较新提交组数为 `min(depth - 1, steps - 1 - i)`。保留最后的等待、原有共享内存环形缓冲和累加顺序。只有确认所有维度完整覆盖时才移除整段拷贝掩码。

| Chunk State 同源消融 | 5 组几何平均 | 通过 |
|---|---:|---:|
| 仅合并提交 | 1.012× | 0 |
| 合并提交再展开，保留原流水线尾部 | 0.993× | 0 |
| 再裁去无效拷贝并重算等待 | 1.125× | 5 |
| 在上一步固定形状和步长 | 1.130× | 4 |
| 再去掉满块掩码 | 1.137× | 5 |

[更强的源码对照](dense.csv)使用全块假设去掉掩码，分别测试普通循环和 `tl.static_range`。每组在能整除问题规模的上游分块中重新选优，5 组共 42 个有效候选，4 组选中静态展开。用种子 881、882 重测，组合改写相对每组入选的源码在连续运行下为 **1.102×**，在单次运行下为 **1.101×**。5 组均更快。覆盖范围只限这些候选与配置。

例如 [B=2、T=4096 的样本](state/2x4096x32x4x64x128x256/) 中，寄存器从每线程 158 个降到 130 个，未观察到 spill。静态机器码变长，长循环不宜照搬。SGLang BMM 虽能复用这段改写，对重新调参的常量化源码仅快 0.6%，单次运行还落后约 1.6%。

[额外消融](scales.py)把 dt 和 dA 两个长度 32 的 FP32 向量直接加载为计算所需布局。按原流水线节奏加载为 1.077×，开头一次性加载为 1.079×，再提前计算缩放值为 1.105×。在同一批 861、862 种子下，保留共享内存的组合版仍有 1.137×，因此入口保留原向量缓冲。

### 2. 递推循环预读

[schedule.py](schedule.py) 把独立的状态和衰减系数按 8 轮一起读取，保持 FP32 递推、BF16 中间写入和最后 FP32 状态的顺序。形状 `1×64×16×8192` 从 33.57 μs 降到 17.31 μs。但 `4×16×64×4096` 和 `4×8×32×16384` 分别只有 0.913×、0.939×，寄存器从 54、72 升到 161、247。静态展开可用 Triton 源码表达，源码版整体还略快。

[stripmine.py](stripmine.py) 另测了保留动态长度的版本。每轮处理 8 块，尾段回到原循环，得到 1.217×。每 4 块按原顺序展开得到 0.957×，每 4 块先成组读取则为 1.148×。这组消融支持独立预读的价值。[边界检查](edges.csv)覆盖 15 种循环长度、4096 与 4080 两种宽度，4 种动态改写均通过。适用范围限无初始状态、无序列切换、无连续批处理的分支。

### 3. 复用已有布局与缩短计算路径

- **GDN** 复用已有的 dot 右操作数共享内存，用 `ttg.local_load` 读成写回布局，减少一次布局中转。单项 1.031×。叠加固定 T、合并提交、提前读取共享内存中的门控值后，独立复测为 1.067×。见 [transforms.py](transforms.py) 和[实例](delta/2x2048x16x128x128/selected.diff)。
- **RMSNorm** 仅在 Llama 模式、归一化激活已舍入至 BF16、权重为 BF16 且 offset 为正零时，缩短最后的加乘路径。保持前面的 FP32 归约和逆标准差不变。直接去掉加零会改变负零的符号，4 组定向输入均能复现。采用 [balanced_rms](further.py) 保留 BF16 加零，4 组均逐字节一致。没有验证所有非正规数和非有限值。
- **KDA WY** 在 T 是 64 的整数倍、grid 精确覆盖时，折叠行谓词，提前读门控并重排程序编号。**QK 融合内核** 提前加载旋转位置编码的 cos 和 sin。两者的增益都随形状变化，见 [schedule.py](schedule.py)。

### 4. 负结果与较弱收益

Chunk Scan 的改进基本可由源码常量化解释。提前加载跳连权重与残差块得到 0.973×。Decode Merge 把掩码读取改为密集读取后再选择得到 0.801×。[FlashAttention 交错 RoPE](https://github.com/Dao-AILab/flash-attention/blob/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0/flash_attn/ops/triton/rotary.py#L13) 消去部分边界分支并提前取 X 得到 1.006×，[Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py#L58) 常量化及去乘一得到 1.012×。后两者只做初筛。SwiGLU 的近似倒数没有稳定收益，也未证明极端输入等价，不建议直接替换。

## 新形状和额外实现

[扩展集](extension.json)增加 32 组，包含 20 组新形状和两种 LayerNorm 各 6 组。两批合计 13 个公开 JIT 入口、89 个内核与形状组合，来自 6 个开源仓库。扩展集使用 851、852 两个新种子，调优的 352 个候选配置均有效。与第一批复测分开汇报。

| 内核 | 改写 | 通过 / 有效 / 计划 | 相对调优原版 | 相对同配置常量化源码 |
|---|---|---:|---:|---:|
| Mamba-2 Chunk State | 按拷贝判断边界，裁剪流水线 | 6 / 6 / 6 | 1.170× | 1.138× |
| SGLang SSD Chunk BMM | 同一规则 | 5 / 6 / 6 | 1.062× | 1.042× |
| SSD State Passing | 每线程至多 4 个元素时预读 8 轮，其余回退 | 4 / 8 / 8 | 1.067× | — |
| SSD State Passing | 每次预读 2 轮 | 5 / 8 / 8 | 1.121× | — |
| [Triton 教程 LayerNorm](https://github.com/triton-lang/triton/blob/c5af85793579a8e26e9224dc9182f56fa309a7ba/python/tutorials/05-layer-norm.py#L49) | 融合三次扫描并固定形状和步长 | 6 / 6 / 6 | 1.584× | 1.058× |
| [FlashAttention 单遍 LayerNorm](https://github.com/Dao-AILab/flash-attention/blob/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0/flash_attn/ops/triton/layer_norm.py#L174) | 固定形状和步长 | 6 / 6 / 6 | 1.129× | 1.000× |

- **边界条件**　新 Chunk State 的归约包含 3、5、7 轮，也覆盖 M、N、K 不能被分块整除的情况。6 组相对原版的范围为 1.089–1.228×。只裁剪流水线并保留全部掩码、保持运行时标量可变，也得到 1.149×。要求归约轮数与分块的前提仍然成立。BMM 最慢一组为 0.986×。
- **递推分组**　初始策略在 8 组上全部使用事先固定的门槛。走回退路径的时间通过原样回放实测。15 轮、宽 4080 时每组 8 轮会留下 7 轮串行尾段，该组仅 0.844×。用固定宽度 2 在更多形状上有益，不能据此对任意长度保证收益。
- **尾段改写**　[后续实验](remainder.py)使用相同的 8 组形状和新种子 891、892。长度已知时，仍按原门槛控制预读，每 8 轮成组，末尾不足 8 轮也按实际剩余数成组。5 组采用新改写、3 组实测回退，整体 **1.198×**，其中 15 轮一组恢复至 **1.188×**。保留动态循环并把预读宽度降到 2，配合同一门槛为 1.140×。规则是在观察这批形状后调整的，仍需新形状验证。
- **两种 LayerNorm**　[改写](norm.py)要求一行完全落在一个 CTA 内，X、权重、偏置和输出无别名。对 Triton 教程版，把三个只执行一轮的循环合并，保留两次归约的原顺序，复用 X 与 X 减均值的结果。只做融合为 1.271×，只在源码固定 i32 参数为 1.496×。对已经单遍读取的 FlashAttention 实现，提前读取权重和偏置仅 0.922×。两个实现均使用 BF16 输入、权重、偏置与输出，均值和逆标准差为 FP32，无残差和 dropout。

[LayerNorm 跨实现对照](cross_norm.csv)另用种子 901、902，在同一批计时中复用相同的 X、Y、权重、偏置和统计量缓冲区，原版各自采用调优胜者。融合并固定形状的教程版相对教程原版 1.592×，相对 FlashAttention 单遍原版 **1.187×**。对单遍版也固定 i32 后只剩 **1.051×**，6 组仅列宽 5120 和 12288 占优，其余 4 组更慢。该对照固定各自原来的分块，没有重调常量化后的配置。不要把教程版的 1.584× 外推到已有单遍实现。

## 如何使用 Chunk State 改写

[可运行入口](state_pass.py)将完整分块与非整齐分块统一到 `partial_reductions` 的 `fixed_interior` 规则。对 K 方向的最后一块保留不足部分的谓词，对 X 和 B 分别检查 M 和 N 能否整除各自的分块。仍要求 T 是 chunk_size 的整数倍。当前只放行记录中的 11 组形状、对应配置、grid 和父 IR，导出前核对优化后文件的 SHA-256。

```bash
cd H20/ops
source ../e16_fla/env.sh
python prepare.py
python state_pass.py --export
python state_pass.py --cuda
```

导出结果在 `work/<shape>.ttgir`。程序中可调用 `state_pass.rewrite(ir, shape, config, grid, args)`，传入含 constexpr 在内的完整参数。检查失败时返回原始文本。11 组都在种子 891 下验证了与原版逐字节一致，另有 66 次不匹配回退检查。换输入、步长、配置或 grid 时重新检查，编译和检查应在计时区间外完成。尚未集成到生产编译器。

## 测量方法与局限

- **形状与输入**　[原计划](plan.json)和[扩展计划](extension.json)给出实际取值。每个内核自选 5–8 组，覆盖不同规模。GDN 和 WY 的顺序是 B、T、H、K、V，chunk 为 64。State 与 Scan 是 B、T、H、组数、head_dim、d_state、chunk_size。BMM 是 B、T、组数、K、chunk_size。Passing 是 B、块数、H、展平状态宽度。QK 是 token 数、Q 头数、KV 头数、头维、旋转维度。Merge 是 B、H、分片数、V 维度。RoPE 是 B、T、H、头维。归一化和 SwiGLU 是行数、列数。
- **基线**　运行固定提交的 JIT 函数，绕开包级 dispatch 与自动调参装饰器。候选空间与实参见 [cases.py](cases.py) 和 [extra.py](extra.py)。Mamba 的两个内核从上游读取配置，BMM 过滤超出问题规模的分块，其余按脚本列举候选。QK 关闭 PDL。Merge 同时搜索串行与树形路径。按形状用种子 101 的 9 个窗口、每个窗口 7 轮选择最快有效配置，冻结 TTGIR，保持 grid、warps、stages、输入与输出精度相同。
- **精度**　主要输入为 BF16。Chunk State 输出 FP32，Passing 读取 FP32 状态、写 BF16 中间结果与 FP32 最终状态。原版对照[独立 PyTorch 公式](reference.py)和[扩展公式](extra.py)，各输出相对 L2 误差小于 0.007，检查输出前后哨兵、有限值和重复运行一致性。所有纳入统计的 TTGIR 改写与同配置原版逐字节一致。46 组复测中最大相对 L2 为 0.000453。允许另行调参的源码对照在误差门槛内有舍入差异。复测中 RMSNorm 的 16384×5120 重调源码在两个种子下均有微小差异，最大相对 L2 为 0.0000152。合成输入、哨兵和重复运行不能证明任意输入或所有内存访问均安全。
- **计时**　[CUDA Graph 和事件](bench.py)测 GPU 时间。连续条件下每次 graph 重放含 4 次或 12 次同一 kernel，计时除以启动次数。每轮随机交错所有实现。筛选每个种子 15 个窗口、每窗口 13 轮，复测每窗口 17 轮。先求窗口内各实现中位时间，计算同窗口比值，再跨窗口和种子依次取中位数。逐形状的时间中位数直接相除可能略有差异。
- **通过标准**　每个种子都要求原版与原样回放的相对时间偏差绝对值中位数 A/A ≤ 2%，至少 12/15 个配对窗口更快，且加速比 ≥ 1 + max(3%, 2 × A/A)。这是筛查规则。未达标的有效形状仍计入几何平均。未测或无效结果不补成 1×。
- **异常记录**　第一批调优共 751 个有效配置，[排除 41 个](excluded.csv)。其中 GDN 9 个超共享内存限制，Chunk Scan 32 个因共享内存、非有限输出、重复结果不一致或参考误差超限而排除。常量化重调另排除 45 个，逐项记录在各组 `static/selection.json`。不能仅从现有记录推断 Scan 异常的根因。

[原版胜者](selection.csv) · [筛选逐次数据](trials.csv) · [筛选逐形状数据](shapes.csv) · [新种子逐次数据](confirmation_runs.csv) · [扩展集胜者](extension_selection.csv) · [扩展集逐形状数据](extension_shapes.csv) · [扩展集逐次数据](extension_trials.csv)
