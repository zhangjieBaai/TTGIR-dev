# E12 · Gluon 公开语言接口对照

**Gluon 能表达本次 TTGIR 的双父缓冲区复用。** [gluon_check.py](../gluon_check.py) 用 `gl.allocate_shared_memory` 物化 H、dH，两次 `warpgroup_mma` 产生 STATE 和 dW。dW 写回前显式转 BF16。四轮 `.slice(t*32,32)` 复用 H 和 dH，dH 切片经过 `.permute([1,0])` 后作为 `mma_v2` 的右操作数。核函数只用了 Gluon 语言接口。离线编译驱动通过内部的 `GluonASTSource` 固定指针对齐与目标，未修改 Gluon 的 IR。

[products.ttgir](products.ttgir) 中有 4 个全局载入、4 个共享分配、8 个带 128×128 父形状的子切片、2 个 warp group dot、4 个 dot 和 1 次 FP32 到 BF16 的转换。离线检查还确认偏移 0、32、64、96 各对应两个父缓冲区。此对照针对 E12 的完整块子图，未复现 Ascend K3 全部逻辑。

## 测量

同一 H100 上，BN=128，8 warps，1 stage。每个种子各测 15 轮，按随机顺序轮换同一输入下的四只 kernel。表中每项先对每个种子求中位数，再取三个种子的中位数，单位 μs。每个种子均通过 `bench.inputs` 的缩放整数 CPU FP64 参考与边界哨兵检查，DW 比较前将参考结果转 BF16。输入范围使 FP32 累加精确。GPU 6 启动前利用率 22%，空闲 3254 MiB，PyTorch 峰值预留 470 MiB。机器有其他常驻任务。

| 实现 | 512 | 1536 | 共享字节 | 寄存器 | LDG | BAR |
|---|---:|---:|---:|---:|---:|---:|
| parent | 55.691 | 145.560 | 49152 | 112 | 40 | 31 |
| replay | 55.481 | 144.798 | 49152 | 112 | 40 | 31 |
| both | 53.182 | 135.520 | 81920 | 101 | 24 | 14 |
| Gluon | 51.953 | 136.256 | 81920 | 93 | 24 | 15 |

parent 与 replay 的机器指令哈希一致。both 与 Gluon 均无 spill，HGMMA 和 HMMA 静态计数分别为 16 和 128，但指令哈希、寄存器和 BAR 计数不同。512 下 Gluon 三个种子均快于 both。1536 下两者排名随种子变化，不能据此断言谁稳定占优。这里验证了 Gluon 的表达能力，未对 Gluon 搜索其他配置。

原始记录见 [404](run_404.json)、[505](run_505.json)、[606](run_606.json)。本对照与 E12 的其他测量使用独立的种子和时间窗口。

## 复现

在 `e12_k3_rh` 目录运行。第二条需将 `GPU_ID` 设为当前空闲的单个 H100 编号。

```bash
CUDA_VISIBLE_DEVICES='' python -B gluon_check.py
CUDA_VISIBLE_DEVICES="${GPU_ID:?}" python -B gluon_check.py --measure 404 505 606
```

运行时读取现有的 `artifacts/{k3,replay,both}_128_8_0.ttgir`，重新编译的 parent 必须与 k3、replay 文件完全一致。所有新增测量与生成代码写入 `gluon/`，保留原始实验文件。
