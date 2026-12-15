# H20 · Mamba-2 Chunk State 流水线复测

在 11 组已有形状上，按形状选择排程相对[上轮流水线裁剪版](../state_pass.py)再加速 **1.052×**，相对逐形状调优的[上游 Triton 内核](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_chunk_state.py#L192)为 **1.215×**。8 组启用新改写，3 组保留上轮结果并实测回退。最值得单独尝试的规则是把本轮 WGMMA 等待移到下一轮共享内存读取之后、缩放计算之前。

[复测明细](confirmed.csv) · [5 组新形状](generalization.csv) · [25 个候选汇总](summary.csv) · [逐形状消融](trials.csv) · [入选配置](selection.json) · [资源上限](resources.csv) · [改写入口](policy.py)

## 两个选择

| 方法与测量条件 | 相对上轮 | 相对调优原版 | 稳定提升 / 有效 / 计划 |
|---|---:|---:|---:|
| 按形状选择，连续运行 | **1.052×** | **1.215×** | 8 / 11 / 11 |
| 统一延后等待，连续运行 | 1.032× | 1.193× | 6 / 11 / 11 |
| 按形状选择，单次运行 | 1.044× | 1.183× | 6 / 11 / 11 |
| 统一延后等待，单次运行 | 1.027× | 1.162× | 5 / 11 / 11 |
| 新形状统一延后等待，连续运行 | 1.034× | 1.144× | 2 / 5 / 5 |
| 新形状统一延后等待，单次运行 | 1.015× | 1.112× | 1 / 5 / 5 |

连续运行每次重放 4 次 kernel。单次运行前写入 192 MiB 缓冲区，写入不计时，这个条件不能保证完全清空 L2。所有结果均为 H20 上独立的前向 kernel，未测端到端性能。比值是基线耗时除以新耗时，再按形状等权取几何平均。11 组沿用同一批形状，复测换了输入和计时顺序。另 5 组在选型后加入，只测试统一规则，未加入分派表。

### 已有形状的连续运行

形状依次为 B、T、头数、组数、head_dim、d_state、chunk_size。单位为 μs。加速按每个窗口的配对时间计算，和时间中位数直接相除略有差异。

| 形状 | 入选排程 | 原版 | 上轮 | 本轮 | 相对上轮 |
|---|---|---:|---:|---:|---:|
| [1x2048x32x4x64x64x128](1x2048x32x4x64x64x128/) | `old` | 13.07 | 10.83 | 10.85 | 0.998× |
| [2x4096x32x4x64x128x256](2x4096x32x4x64x128x256/) | `after_load` | 52.18 | 48.47 | 44.28 | 1.094× |
| [4x2048x64x8x64x128x128](4x2048x64x8x64x128x128/) | `old` | 124.50 | 101.80 | 101.82 | 1.000× |
| [1x8192x16x2x128x128x256](1x8192x16x2x128x128x256/) | `before_fence` | 48.28 | 46.05 | 44.46 | 1.036× |
| [2x3072x32x8x64x64x64](2x3072x32x8x64x64x64/) | `heads3` | 37.54 | 32.52 | 30.83 | 1.054× |
| [2x3072x32x4x64x128x96](2x3072x32x4x64x128x96/) | `heads3` | 55.74 | 45.34 | 41.77 | 1.086× |
| [1x5120x32x4x64x128x160](1x5120x32x4x64x128x160/) | `old` | 39.39 | 32.86 | 32.84 | 1.001× |
| [2x3584x16x2x64x64x112](2x3584x16x2x64x64x112/) | `pair` | 20.36 | 18.74 | 17.82 | 1.052× |
| [2x4608x16x2x80x96x144](2x4608x16x2x80x96x144/) | `group_late` | 59.88 | 50.02 | 44.51 | 1.124× |
| [2x6144x32x8x96x128x192](2x6144x32x8x96x128x192/) | `after_load` | 135.78 | 120.67 | 114.89 | 1.050× |
| [1x7168x32x4x128x80x224](1x7168x32x4x128x80x224/) | `group_late` | 74.68 | 63.21 | 58.36 | 1.083× |

前 5 组和后 6 组相对上轮分别为 1.036×、1.065×，相对同场原版分别为 1.181×、1.245×。`old` 表示没有候选同时通过两轮筛选，计时使用同一个上轮内核。回退测量中约千分之二的差异属于本轮重复测量的波动范围。

## 机制与消融

1. **等待位置**　[retime.py](retime.py) 保留旧版共享内存环形缓冲。上一轮异步矩阵乘法读取 X 和已缩放的 B。X 多出一个槽，允许下一次预取先发出。下一轮读入原始 B、dA 和 dt 后执行上轮 `warp_group_dot_wait`，再计算缩放系数、写入缩放后的 B 和发出依赖累加器的新 dot。保留末轮等待。两 warp 的同步 `tt.dot` 路径沿用原排程。筛选时 `after_load` 为 1.032×，提前发拷贝 `issue` 为 0.995×，等到下一轮 fence 前的 `before_fence` 为 0.997×，后者在个别形状入选。
2. **共享内存生命周期**　[reorder.py](reorder.py) 把展开后环形槽的索引换成每轮独立的共享内存描述符。由编译器按生命周期复用空间。保留原拷贝谓词、dot 顺序和最后一个使用描述符的等待，按照已发出且较新的提交组数调整 `async_wait`。单缓冲仅 0.816×，深度 3 为 1.010×，一次性预取全部为 0.937×。`pair` 用深度 4，把相邻两轮的拷贝合并提交和等待，尾部奇数轮单独处理。
3. **头与分块顺序**　[locality.py](locality.py) 在固定 grid 内重排 y 和 z，让相邻 CTA 先处理同一个 chunk 的不同头。`heads3` 采用全部头和深度 3。`group_late` 采用共享 B 的同组头、深度 2，等到下一轮写入缩放 B 后、fence 之前再等上轮 WGMMA。该组合筛选几何平均为 0.990×，范围 0.874–1.122×，因此只在通过门槛的形状上采用。
4. **负结果**　[staging.py](staging.py) 让未缩放的 B 直接进入寄存器，四组排程为 0.902–0.933×。两次 WGMMA 共用一次最终等待并延长两对输入描述符的生命周期，深度 4 时为 0.992×。这两条路径均未入选。部分候选在短归约或同步 dot 路径会生成相同代码，25 表示排程选项数。

[CUDA 驱动查询](resources.py)显示，`2x4096x32x4x64x128x256` 的 `after_load` 把每线程寄存器数从 130 降到 128，每个 CTA 仍用 49,920 字节共享内存，每 SM 可驻留 CTA 上限从 3 增到 4。另一组 `2x4608x16x2x80x96x144` 的 `group_late` 把共享内存从 41,728 降到 36,224 字节，上限从 5 增到 6。这里记录的是资源上限，实际占用率和各因素的独立贡献尚未测量。

## 验证与使用

- 原版按 [bench.py](../bench.py) 逐形状调优，保持分块、grid、warps、stages、精度相同。每次比较都含原版、原样 TTGIR 回放和上轮改写。核对原版与回放 SASS，独立 PyTorch 参考相对 L2 小于 0.007，校验哨兵、重复运行、逐字节一致性。输入 X 和 B 为 BF16，dt、dA 和输出为 FP32。
- 筛选种子依次为 911–918，每组方法使用两个种子。每个种子 15 个窗口，每窗口随机交错 13 轮。原版与原样回放的相对偏差中位数不超过 2%，候选相对上轮至少赢 12 个窗口，配对加速至少达到 1 + max(3%, 2 × 偏差)。两次均达标后，按较低的那次加速排序。选型后冻结 [selection.json](selection.json)。复测种子 921、922，新形状 941、942，每窗口 17 轮。
- 在 `H20/ops` 下可用 `from pipeline.policy import rewrite`，调用 `rewrite(ir, shape, config, grid, args)`。传入包括 constexpr 的完整参数，沿用上轮的父 IR、形状、grid、配置、步长、类型、对齐和别名检查。仅放行原先 11 组。指定 `uniform=True` 可使用统一延后等待。未匹配的输入直接返回原始 IR。选型、检查和编译应在计时外完成。
- 在 `H20/ops` 执行以下命令。第一行仅用 Python 标准库从样本重算统计。后续检查需要 [上轮环境](../REPRODUCE.md)，首次准备需访问上游源码或使用本地缓存。导出目录为 `work/pipeline`，回退形状的差异文件为空。

```bash
python -m pipeline.report
source ../e16_fla/env.sh
python prepare.py
CUDA_VISIBLE_DEVICES="" python -m pipeline.verify --export
python -m pipeline.verify --cuda
python -m pipeline.resources
```

如需重新计时，在[干净的复现实验目录](../REPRODUCE.md)先跑完上轮，复制 `pipeline/*.py` 和 `pipeline/unseen.json` 到该目录下的 `pipeline/`。以下脚本默认跳过已经存在的计时结果。调优胜者改变时需重新检查编译后的 IR 是否匹配这些模式。

```bash
for phase in screen stage order shift; do python -m pipeline.run "$phase"; done
python -m pipeline.report --select
python -m pipeline.run confirm
python -m pipeline.unseen
python -m pipeline.report
python -m pipeline.verify --cuda --export
python -m pipeline.resources
```
