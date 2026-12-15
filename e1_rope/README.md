# E1 · 残差加法与 RoPE 的跨 CTA 同步

**问题**　在两个 CTA 已经分工的条件下，能否把独立的正弦、余弦加载移到 cluster 到达与等待之间？如果能，是否胜过直接改源码？

[算法源码](kernels.py) · [TTGIR 改写与反汇编](build.py) · [配对计时](experiment.py) · [全量结果](results/summary.csv) · [机器指令编码哈希](artifacts/meta.json)

## 算法和对照

连续 FP32 输入为 M×256，系数为 M×128。返回残差 R=X+Skip 和旋转后的输出 Y。将 R 沿最后一维分成 A、B 两半，Y 的两半分别是 A×cos−B×sin 和 B×cos+A×sin。每个 cluster 处理一行，各 CTA 写入一半 R，再读取对方的半行。两次系数加载与 R 的写入无依赖。每行使用独立地址。

| 版本 | 作用 |
|---|---|
| source / replay | TLE 完整同步紧跟残差写入。源码与原样 TTGIR 回放的机器指令编码相同，用于 A/A |
| two_calls | TLE 分别传入 arrive、wait，本机低层生成两个完整 cluster 屏障 |
| adjacent | 通过 TTGIR 用一对紧邻的 ttng.cluster_arrive、ttng.cluster_wait 替换 TLE 操作 |
| split | 相对 adjacent 仅后移 wait，保持 relaxed=false，所有 CTA 均无条件参与 |
| late | 源码先读系数、再做一次完整同步、最后读对方的残差 |
| paired | 标准 Triton，每个线程同时持有配对元素，单 CTA 内计算，无跨 CTA 交换 |

source 的 PTX 还包含 CTA 屏障，因此 **adjacent / split** 才能隔离移动 wait 的影响。对照 [紧邻 IR](artifacts/normal_w4_adjacent.ttgir) 与 [拆分 IR](artifacts/normal_w4_split.ttgir)，以及 [拆分版 SASS](artifacts/normal_w4_split.sass)。在 1 和 4 warp 时，分别有 8 和 2 条 LDG 进入同步窗口。未采集硬件停顿计数器，指令位置本身无法量化隐藏的延迟。

[内联 PTX 对照](inline_control.py) 使用普通 Triton 的内联汇编入口，在 1 和 4 warp 的普通加载下均复现了 split 的机器指令编码，分别用 1、256、4096 行做了 CPU 对照。[结果](artifacts/inline.json) 说明这属于前端原生操作的接口差异。内联 PTX 依赖特定 NVIDIA 指令，不计入标准源码调优组。

## 实测

H100，表中每格依次为两轮持出测量的中位时间，单位为微秒。固定普通系数加载、每 CTA 4 warp。跨 CTA 的残差读取始终为 volatile。

| M | adjacent | split | late | 调优后 paired |
|---:|---:|---:|---:|---:|
| 256 | 2.222 / 2.221 | 2.210 / 2.210 | 2.265 / 2.269 | 1.280 / 1.279 |
| 4096 | 12.504 / 12.507 | 12.510 / 12.515 | 12.372 / 12.374 | 3.703 / 3.703 |
| 32768 | 131.729 / 131.785 | 123.375 / 123.436 | 114.933 / 115.003 | 56.394 / 56.418 |

以 3 个行数、2 种 warp 数、2 种系数加载组成 12 个测试点。相对 adjacent 有 3 点通过两轮加速门槛，全部在 32768 行。相对调优后 TLE 或 paired，各有 0 点通过。以大输入普通 4 warp 为例，移动 wait 得到 1.068×，但只改源码顺序的 late 更快，paired 更快约 2.19 倍。该任务优先使用单 CTA 版本。双 CTA 分工是为验证同步机制选择的实验条件。

## 验证和复现

- 分别从 5 个 paired 配置及 8 个 TLE 配置中按行数选取中位时间最短者。种子 101 选型，202 和 303 两个独立进程复测，复测不改选择。普通加载与 volatile 的消融见 CSV。源码搜索空间有限。
- 每个进程 171 次对照，覆盖单 cluster、零值、相消、随机数和全部计时规模。残差以 FP64 计算并舍入 FP32 后逐位数值相等，旋转用 CPU FP64 参考，rtol 和 atol 均为 2e-6。最大绝对误差 4.74e-7 以内，首尾哨兵未变。
- CUDA Graph 每次重放 32 次，CUDA Event 计设备时间。15 个随机顺序配对样本，每臂每样本目标至少 10 ms。同一组重复使用相同缓冲区，不计分配、编译、图捕获和 CPU 参考。CSV 中 speedup 为配对延迟比 ref/split 的中位数，lo、hi 为 10000 次样本 bootstrap 的 95% 区间。每轮 A/A 噪声不超过 2%，至少 12 次胜出且加速比达到 1+max(3%,2×噪声)，两轮都满足才接受。A/A 最大约 0.23%。
- [选型](results/selection.json) · [复测 202](results/run_202.json) · [复测 303](results/run_303.json)。共享节点上用 CUDA_VISIBLE_DEVICES 选择一张卡，未取得独占权。配对区间只描述本轮样本。

在本目录执行，会覆盖同名测量文件。依赖包含 TLE 的本机 Triton、PyTorch、NumPy 和 cuobjdump。

```bash
export CUDA_VISIBLE_DEVICES=0
python experiment.py --select --seed 101
python experiment.py --seed 202
python experiment.py --seed 303
python analyze.py
python inline_control.py
```

异卡复测保持 GPU 0 的源码选型与机器码哈希，单独在 GPU 1 使用种子 805。12 个测试点中，相对紧邻同步通过门槛的仍为相同的 3 点。32768 行、普通系数、4 warp 的配对中位数为 1.0689×，未超过调优后的源码对照。[原始样本](results/replica/run_805.json)
