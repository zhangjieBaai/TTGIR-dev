# E15 · 在已直融的 TZA → DAK 上再改写第二次矩阵乘法

[E13](../e13_k3_tza/README.md) 的工作区版能省掉一次 BF16 往返。这里直接取 [12 个直融源码候选](../e13_k3_tza/run_102.json) 中最快的 `fused_8_1_1` 和[对应的 TTGIR](../e13_k3_tza/fused.ttgir)，检验在强基线上是否还能继续提速。

[chain.py](chain.py) 保留第一次计算和 BF16 舍入。将 `DAK = A.T @ TZA` 改写为 `DAK.T = BF16(A @ ZB.T) @ A` 再转置写出。[shared](shared.diff) 在共享内存放置第二次乘法的左操作数，[reg](reg.diff) 尝试用 `ttg.convert_layout` 直接提供寄存器左操作数。两者都保持原启动参数、8 个 warp、3 stages 和 1024 个独立 64×64 块。

| 种子 | 直融 Triton μs | shared μs | 配对加速 | reg μs | 配对加速 |
|---|---:|---:|---:|---:|---:|
| [202](run_202.json) | 18.509 | 18.633 | 0.995× | 20.107 | 0.922× |
| [303](run_303.json) | 12.725 | 12.750 | 1.002× | 13.702 | 0.930× |

**建议保留直融源码。** reg 的布局转换仍需要跨线程交换，静态 STS 12 → 14，LDS 8 → 12，BAR 5 → 7，寄存器 42 → 58。shared 的这些指标与父版本相同，也没有稳定优势。两个进程的设备和共享负载不同，比较限于同轮随机顺序测得的配对比值。两种改写均通过 CPU 参考、边界哨兵和额外的稠密 BF16 输入对照。

复现需要相邻的 E12、E13 与 E1 目录。脚本只归一化 E13 源文件重命名前后的调试路径，并核对原始源码和原样 TTGIR 回放的 SASS 哈希。

```bash
export CUDA_VISIBLE_DEVICES="${GPU_ID:?}"
for seed in 202 303; do python -B run_chain.py "$seed"; done
```
