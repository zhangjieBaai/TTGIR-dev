# E16 · Flash Linear Attention 的 KDA 前向

**同一份原始 Triton 编译得到的 TTGIR 经改写后，KDA 的状态更新与输出融合内核加速 1.080× 至 1.134×。替换进完整 KDA 前向后，配对加速为 1.014× 至 1.026×，未达到 3% 的项目门槛。** 只测前向，未测反向和整模型。

[公开源码](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_fwd_h.py#L53) · [K=128 父 TTGIR](k128/parent.ttgir) · [改动](k128/both.diff) · [改写结果](k128/both.ttgir) · [改写脚本](rewrite.py) · [所有配对结果](results.csv)

## 结果

H100 80GB，BF16，B=4，T=512，H=HV=8，V=128，chunk=64，K 为每个 head 的 key 维度。两个数字对应独立进程的两次复测。核函数的种子为 501、502，完整前向为 602、603。耗时单位为 μs。每个速度比取同组原版耗时除以改写耗时后再取中位数。

| 测量范围 | 原始 FLA Triton | 同源 TTGIR 改写 | 配对加速比 |
|---|---:|---:|---:|
| H/O 融合内核，K=64 | 13.976 / 14.024 | 12.944 / 12.976 | 1.080× / 1.080× |
| H/O 融合内核，K=128 | 17.920 / 17.760 | 15.808 / 15.688 | 1.134× / 1.133× |
| 完整 chunk_kda 前向，K=64 | 51.968 / 51.704 | 50.976 / 51.032 | 1.019× / 1.014× |
| 完整 chunk_kda 前向，K=128 | 79.200 / 79.344 | 77.240 / 77.408 | 1.026× / 1.025× |

这四行每轮均胜出 15/15 组。原始源码和原样回放生成的 SASS 指令字哈希一致，原版与回放的中位相对偏差为 0.06% 到 0.44%。机器有其他常驻任务，显存紧张，绝对延迟不能作为独占卡成绩。各轮完整前向中的其他上游阶段共用各自的自动调优结果。完整算子仅用冻结的配置替换目标 kernel 的启动，动态分支和其余 FLA 代码不变。

## 上游基线

- 源码固定在 `fla-org/flash-linear-attention@dba85e970e6cc7da117a3375f0b029f481754531`。直接编译其 `chunk_kda_fwd_kernel_h_o` 的 JITFunction，[原始文件](https://github.com/fla-org/flash-linear-attention/blob/dba85e970e6cc7da117a3375f0b029f481754531/fla/ops/kda/chunk_fwd_h.py) 哈希与上轮清单相同。上游目录的 995 个普通文件均与[源码归档](upstream/github.tar.gz)字节一致。
- [bench.py](bench.py) 读取并核对上游 H100 配置集合，为每种形状单独搜索 BV∈{16,32,64}、warps∈{2,4}、stages∈{2,3,4}。仅使用原始源码，9 组随机顺序，按中位耗时选出 [K=64](k64/selection.json) 的 BV=32、4 warps、4 stages 和 [K=128](k128/selection.json) 的 BV=32、4 warps、3 stages。改写固定 shape、函数签名、精度、grid、warp 数与流水线级数。
- K=64 的 18 个候选全部实测。K=128 的 12 个候选实测，另 3 个超出 H100 单 CTA 共享内存上限。另有 3 个 BV=64、2 warps 配置的每线程栈为 1000 到 1192 字节，当时 GPU 初始化后不足 650 MiB 可用，主动跳过，详见 [离线资源记录](logs/stack.log)。K=128 的结论限于测过的候选。
- 每次编译原始 JIT 后校验其 TTGIR 与冻结文本完全相同。重复加载未变的 TTGIR 作回放对照。[holdout.py](holdout.py) 使用上游 H/O 子图的独立输入。[full.py](full.py) 经公开的 `chunk_kda` 入口构造生产者、状态传播和输出，使用进程内临时替换固定 H/O 启动配置，核对实际命中，退出后恢复。完整前向使用标准化 Q、K，logsigmoid 门值，关闭 initial state、final state 和变长分支。完整前向其他内核的调优清缓存区设为 32 MiB，以适应共享节点。601 为额外的 tri 对照，使用 64 MiB。

## TTGIR 改写和消融

`Aqk` 是 64×64 的块内注意力矩阵。基线先从共享内存读到 blocked 布局，应用下三角选择，写回新的共享区，再加载成矩阵乘法左操作数。改写保留异步拷贝的越界补零，直接以 `#ttg.dot_op` 的布局从共享内存读取，在对应的寄存器位置生成三角谓词并选择值。每轮少一次共享内存中转。上三角输入允许为任意值。无需假定上游预先清零。

| 版本 | K=64 加速比 | K=128 加速比 | 改写 |
|---|---:|---:|---|
| swizzle | 约 1.00× | 约 1.00× | 只改 Aqk 共享布局的 vec 与 maxPhase |
| group | 约 1.01× | 约 1.00× | 同一块、同一等待点的异步拷贝合并提交 |
| tri | 1.068× / 1.068× | 1.126× / 1.123× | 改共享布局并在 dot 操作数上完成掩码 |
| both | 1.080× / 1.080× | 1.134× / 1.133× | tri 加合并提交，按原流水距离调整 wait 数 |

K=128 的 both 使每线程寄存器从 164 降至 143，共享内存从 180 降至 176 KiB，静态 STS 从 6 降至 2，BAR 从 11 降至 10，HGMMA 均为 28，无 spill。K=64 寄存器从 112 降至 102，共享内存从 144 降至 140 KiB。以上是编译结果。此变换只匹配本提交和已核对的固定模板，尚未证明其他高层实现无法表达。

## 精度与计时

使用独立 [CPU 参考](reference.py) 实现块递推。除了完整长度，还测了 T=1、63、65、128、257，检查首尾哨兵、稀疏构造和稠密随机输入，所有改写与原版的 BF16 输出逐字节相等。完整前向还对照 FLA 的 `naive_recurrent_kda` CPU 实现，检查相对 L2 小于 1%。没有运行上游全套测试。

初测长计时窗口明显受其他任务切换影响，见 [pilot.csv](pilot.csv)，故统一重做源码选型和测量。正式测量预热后用 CUDA Event 计时。每张 CUDA Graph 连续调用 4 次，复用输入和分配。每组随机交错 31 次，各版本分别取每图耗时除以 4 的中位数，独立重复 15 组。选型用 11 次交错、9 组。原始窗口全部保留。测量反映短窗口下的典型 GPU 执行耗时，不含编译、调优、Python 分派或排队延迟。通过条件为回放偏差不超过 2%，至少 12/15 组更快，且中位加速超过 3% 和两倍回放偏差。两条完整前向记录均仅作为小幅改善报告。

## 隔离与复现

本机新建 `.venv`，禁止系统 site-packages，Python 3.12.3、PyTorch 2.12.0+cu130、上游 Triton 3.7.0、FLA 0.6.1。用已有独立环境的包文件副本初始化 PyTorch、Triton 和 CUDA 依赖，小型依赖也复制到新环境。没有修改原环境。FLA 启动时推荐在 Hopper 上使用 Triton 3.9 或更新版本，本次沿用与这份 PyTorch 配套的 3.7。缓存和家目录仅在实验子 shell 和此目录内重定向。[系统检查前](logs/host_before.txt) 与 [检查后](logs/host_after.txt) 的系统包版本、路径及 FlagTree 和 triton 文件哈希完全一致。

目录下执行以下命令即可离线重算，使用 Python 标准库。

```bash
python -B summarize.py
```

本机已配置环境。使用独立子 shell 可使环境变量仅对以下命令生效，在运行前将 GPU_ID 指向有余量的单张 H100。new64 是新结果目录。上游源码路径变化时，因调试位置也会改变，必须重新冻结。

```bash
(
  export GPU_ID="${GPU_ID:?}"
  source env.sh
  python bench.py new64 4 512 8 64 128 0
  for seed in 501 502; do python holdout.py new64 "$seed" 0; done
  for seed in 602 603; do python full.py new64 "$seed"; done
)
```

首次克隆仓库后，在 `e16_fla/` 目录执行以下命令，创建独立环境并从仓库内的归档解压上游源码。GPU 测试依赖 CUDA 驱动、cuobjdump 和 nvidia-smi。脚本对生成的 TTGIR 有严格断言，若新选型生成不同模式，应检查对应的新 IR。

```bash
(
  mkdir -p cache/home tmp
  python3.12 -m venv --copies .venv
  source env.sh
  python -m pip install -r requirements.lock
  python extract.py
  echo "$PWD/upstream/fla-src" > "$VIRTUAL_ENV/lib/python3.12/site-packages/fla-src.pth"
)
```
