# E4　共享内存生命周期及对齐

**结论**　把第一块共享内存的释放位置移到最后一次同步读取之后，编译器将两次分配复用到同一片共享内存。每个 CTA 的共享内存需求减半，寄存器和同步指令增加。两轮性能都未达预设的 3% 改进门槛。省略 Gluon 中人为增加的延寿操作即可得到相同的 SASS 指令编码，因此这个案例不支持 TTGIR 独有的性能优势。

## 改动与反例

[FP32 向量加法](stage.py) 每个 CTA 使用 4 个 warp 处理连续 4096 元素。以两个独立的 16 KiB 共享区存放两个输入，再分别读入寄存器。这是为了隔离生命周期影响而构造的微实验。实际加法可直接在寄存器里完成。

- [source](source.ttgir) 使用 Gluon 内部方法 `_keep_alive()` 延长第一块的生命周期，强制与第二块重叠。[replay](replay.ttgir) 从同一份 TTGIR 文件重新编译，SASS 编码及资源与源码相同。
- [short](short.ttgir) 在第一个 `ttg.local_load %a` 后、第二个 `ttg.local_alloc` 前插入原来位于第二次加载之后的 `ttg.local_dealloc %a`。该值没有别名、异步操作和后续读取。不能将同一改写直接套用到异步 kernel。
- [natural](natural.ttgir) 省略两次人为延寿，由编译器推断生命周期。两轮中 SASS 编码与 short 均相同。
- [align128](align128.ttgir) 在 replay 上仅为两次 `ttg.local_alloc` 指定 `alignment = 128 : i32`。本机 Gluon 的 allocate_shared_memory 没有单独的 alignment 参数；当前大小本身就是 128 的倍数，SASS 编码与 replay 相同。未覆盖全部布局及其他可间接指定对齐的方式。
- [plain](plain.ttgir) 直接用 Gluon 加法，作为无需共享区的源码对照。

| 版本 | 每 CTA 共享字节 | 每线程寄存器 | BAR | STS / LDS |
|---|---:|---:|---:|---:|
| source、replay、align128 | 32768 | 62 | 2 | 16 / 16 |
| short、natural | 16384 | 72 | 3 | 16 / 16 |
| plain | 0 | 48 | 0 | 0 / 0 |

指令数来自 cuobjdump 静态反汇编。全部版本无 spill。没有采集动态硬件计数器。

## 实测

H100 80GB HBM3，GPU 3 有显存常驻，开始检测时利用率 0%。每轮用新进程和新种子，六个版本在两种规模下均与 CPU FP32 逐元素完全一致，输出前后哨兵均保持不变。使用同一输入，预热后每个 CUDA Graph 含 32 次启动，每轮随机排列 15 组配对样本，目标每个版本每样本至少约 15 ms。A/A 取源码与原样回放延迟比偏离 1 的绝对值中位数。表中时间是每次启动的中位数，单位为微秒。

| 种子 | CTA 数 | replay | short | natural | plain | replay / short 配对中位数 | short 胜数 | A/A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 831 | 256 | 3.445 | 3.397 | 3.400 | 3.165 | 1.0140 | 15/15 | 0.0245% |
| 932 | 256 | 3.460 | 3.390 | 3.391 | 3.161 | 1.0206 | 15/15 | 0.0195% |
| 831 | 2048 | 35.069 | 35.121 | 35.127 | 35.605 | 0.9985 | 1/15 | 0.0252% |
| 932 | 2048 | 35.039 | 35.119 | 35.123 | 35.598 | 0.9977 | 0/15 | 0.0277% |

## 复现

[计时脚本](run.py) 复用项目 e1_rope 的计时与启动函数。脚本会覆盖同名产物。两轮原始数据含资源、SASS 编码哈希、各样本次序和时间，见 [831](run_831.json) 与 [932](run_932.json)。

```bash
cd /root/TTGIR-dev/H100/e4_smem
CUDA_VISIBLE_DEVICES=3 python run.py 831
CUDA_VISIBLE_DEVICES=3 python run.py 932
```
