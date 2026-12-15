# E12 · H 与 dH 的共享内存子视图和异步预取

**H100 空闲复测，1536 个独立块，109.40 / 109.32 μs → 89.44 / 89.43 μs，配对加速 1.223× / 1.222×。** [原始 Triton](source.py) 先参加 44 个源码配置的选型，最快的 `k3_128_8_0` 生成[父 TTGIR](artifacts/k3_128_8_0.ttgir)。固定其参数与 grid，先[复用子视图](views_128_8_0.diff)，再[改写异步预取](async_128_8_0.diff)。可直接查看[完整差异](full_128_8_0.diff)和[最终 TTGIR](artifacts/overlap_128_8_0.ttgir)。

## 从冻结的 K3 取出哪段计算

[Ascend 冻结 HIR 分析](../k3_audit/README.md) 对应 [K3 源码的 _rh_tile](../../../triton_version/src/kda_triton/_kernels/finalize.py#L270) 与 [HIR 的第一个子视图](../../../triton_version/src/kda_triton/_ir/dynamic/input.mlir#L270)。源码给 RH 重新加载两个紧凑块。冻结 HIR 让 RH 继续使用 STATE、dW 已经载入的 H 和 dH 这两个 128×128 L1 缓冲区。子块只有 32 行，物理寻址仍要服从父布局。这个区别在连续的逻辑张量上不明显。

每个完整块取一个 head 和一个 64 行 chunk 的数据。VN、DS 为 64×128，H、dH 为 128×128，四者都是 BF16。FP32 累加，按下式写出全部三个结果。

- `STATE = VN @ dH.T`，输出 FP32。
- `dW = BF16(DS @ H.T)`，保留中间舍入。
- `RH[t] = H[32*t:32*t+32] @ dH[32*t:32*t+32].T`，t 为 0 至 3，输出四个完整的 FP32 32×32 块。

移植子图用独立连续的输入输出，省去原 K3 的双 head 交错、尾块、slot 填充和后续计算。所测加速不代表 K3 全核或 Ascend 的加速。原算法版权见 [LICENSE_FLA_NPU](LICENSE_FLA_NPU)。

## 两处改写与消融

1. [rewrite.py](rewrite.py) 在两次 WGMMA 之后复用 H 与 dH 对应的 `ttg.local_alloc`。用 8 个 `ttg.memdesc_subslice`，按行偏移 0、32、64、96 切片。保留父分配形状 128×128 和 NVIDIA 共享内存布局，经 `ttg.local_load` 供 4 次 RH 的 MMA 使用。移除 8 个重新读全局内存的 `tt.load`，逻辑上每块少读 64 KiB。没有把 Ascend 的 NZ 地址偏移搬到 GPU。
2. [pipeline.py](pipeline.py) 提前发出 VN、dH、H、DS 四组 `ttg.async_copy_global_to_local`。bulk 在第一个 WGMMA 前等完所有组。overlap 先等待到最多剩两组，等前两组就绪即可计算 STATE，在 dW 前等完剩余组。保留 CTA 屏障和共享操作数栅栏。PTX 自动检查 4 次提交和 `wait_group 2/0`。异步调度是 H100 上的扩展实验。
3. 本例无动态循环，8 warps，1 stage。连续 BF16 行、16 字节对齐，四个输入只读，输出独立且与输入无别名。改写仅匹配固定编译器模板。缺少这些条件时不能直接移动载入或延长共享缓冲区寿命。

| 1536 个块，空闲 H100 | 种子 202 μs | 种子 303 μs | 配对加速 | 共享 KiB/CTA | 寄存器/线程 | LDG / LDGSTS | BAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 Triton | 109.403 | 109.322 | 1 | 48 | 112 | 40 / 0 | 31 |
| both，复用两块 | 99.064 | 99.095 | 1.104 / 1.103 | 80 | 101 | 24 / 0 | 14 |
| bulk，再加四组异步搬运 | 89.648 | 89.669 | 1.220 / 1.219 | 112 | 76 | 0 / 24 | 12 |
| overlap，再分两次等待 | 89.440 | 89.435 | 1.223 / 1.222 | 112 | 73 | 0 / 24 | 12 |

静态 SASS 中 HGMMA / HMMA 始终为 16 / 128，均无 spill。LDGSTS 承担了异步全局读取。静态指令数与逻辑读写量不能当作实测 HBM 事务。1536 块下，分两次等待相对一次等完只相差约 0.25%，主要收益来自复用和异步搬运。增大共享内存消耗会限制其他形状的并发度。

## 选型和对照

- 在最初的共享节点上，[资源筛选](resources.py) 排除每线程栈超过 1200 字节的 4 个候选，避免显存不足。[40 个候选](run_101.json) 覆盖 K3 风格源码、用 reshape / permute / tl.split 显式复用的源码、BN 32/64/128、1 到 16 个 warp 和两种加载顺序。64 个块时最优来自另一组源码，只作消融。512、1536 块时均选出 `k3_128_8_0`。在 [202](run_202.json)、[303](run_303.json) 单独试 H、dH 和双侧复用。[707](async_707.json)、[808](async_808.json) 加入异步方案，1536 块时得到 1.220× / 1.225×。
- GPU 资源充足后，[idle.py](idle.py) 重做[全部 44 个候选](idle/run_101.json)的源码搜索，7 组随机顺序选中位耗时最低者。1536 块仍选中同一份父 TTGIR，表中结果来自独立进程 [202](idle/run_202.json) 和 [303](idle/run_303.json)。两次独立复测的另一个源码族优胜者分别为 110.798 和 110.826 μs。512 块时，另一个源码 `split_32_2_0` 胜出，复测约 38.95 μs。改写所用父源码 40.80 / 40.82 μs，改写后 33.50 / 33.48 μs。此点仅为消融，未用 38.95 计算同源加速比。
- [Gluon 子视图对照](gluon/README.md) 和 [Gluon 异步对照](async_control.py) 分别复现两步。后者完全通过 Gluon 前端构建，生成相同数量的子视图和异步拷贝及相同的等待序列。[1111](gluon_async/run_1111.json)、[1212](gluon_async/run_1212.json) 同轮测得 1536 块时 Gluon 90.72 / 90.93 μs，TTGIR 90.34 / 90.51 μs。512 块时 Gluon 34.17 / 34.58 μs，TTGIR 33.37 / 33.44 μs。另保留负载变化时的 [909](gluon_async/run_909.json) 和 [1001](gluon_async/run_1001.json)。普通 `tl` 的算术切分没有在本次选型中产生同样高效的搬运调度。Gluon 的显式共享内存接口能表达这套优化。
- [bench.py](bench.py) 在同一输入上按 CUDA Graph 每图 4 次启动、预热后 CUDA Event 计时。15 组随机顺序，以单组原版耗时除以改写耗时，再取中位数。原样回放与原版机器码哈希相同。表中 6 次对比均赢 15/15 组，原版对回放的中位相对偏差低于 0.04%。绝对值受 GPU 负载、时钟和缓存影响。
- 全量对照使用可精确累加的缩放整数、单位矩阵、零块和 4 种行偏移。三个输出分别与 CPU FP64 参考转输出类型后逐元素相等并检查首尾哨兵。异步 Gluon 对照另用两组正态 BF16 和零块，对所有实现与原版逐字节比较。

## 复现

在本目录执行，需要本机 Triton 3.6.0 构建、H100 和 cuobjdump。先设定一个可用的 GPU_ID。重测会写入相应记录，建议保留原始副本。新环境的源码绝对路径或工具链会改变 IR，需先重新搜索。异步脚本固定匹配 `k3_128_8_0`，当选型改变时应先检查新的父 IR。

```bash
CUDA_VISIBLE_DEVICES='' python -B resources.py
export CUDA_VISIBLE_DEVICES="${GPU_ID:?}"
python -B bench.py 101 2.5
for seed in 202 303; do python -B bench.py "$seed" 24; done
for seed in 707 808; do python -B async_check.py "$seed"; done
for seed in 101 202 303; do python -B idle.py "$seed"; done
python -B async_control.py 1111 1212
cd ..
python -B summarize_k3.py
```
