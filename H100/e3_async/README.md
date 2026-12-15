# E3 · 固定流水线的矩阵乘法等待深度实验

**结论**　在本机 H100 上，保持编译器生成的四阶段流水线，单独收紧循环里的异步拷贝等待条件会降低性能。每轮排空全部组比允许 4 组未完成的基线耗时增加约 52.6%。本实验是负对照，未观察到超越源码的加速。

## 实验设计

[矩阵乘法源码](probe.py) 固定 M=N=K=1024，FP16 输入，FP32 累加和输出。每个 CTA 使用 2 个 warp，tile 为 64×64×32，grid 为 16×16。源代码对照只变更 num_stages，其他参数固定。

[编译与验证](run.py) 从 stage4 导出 [wait4.ttgir](wait4.ttgir) 后，保留 SSA token、拷贝组、循环结构和循环结束时的排空操作。只降低循环内一处 ttg.async_wait 的 num，生成 [wait2.ttgir](wait2.ttgir) 和 [wait0.ttgir](wait0.ttgir)。更小的值允许更少的未完成组，避免引入过早读取。没有尝试高于原值的等待深度。

| 实现 | 循环等待深度 | 共享内存 KiB/CTA | 寄存器/线程 | 种子 802 中位 μs | 种子 913 中位 μs |
|---|---:|---:|---:|---:|---:|
| 源码 stage2 | 0 | 8 | 120 | 15.096 | 15.095 |
| 源码 stage3 | 2 | 16 | 125 | 10.414 | 10.418 |
| 源码 stage4 | 4 | 24 | 125 | 10.227 | 10.223 |
| 源码 stage5 | 6 | 32 | 125 | 10.104 | 10.107 |
| 原样回放 wait4 | 4 | 24 | 125 | 10.221 | 10.220 |
| TTGIR wait2 | 2 | 24 | 125 | 10.597 | 10.602 |
| TTGIR wait0 | 0 | 24 | 125 | 15.595 | 15.595 |

**源码边界**　标准 tl.dot 的 num_stages 调整会连带改变缓冲区和指令，测得的等待深度 0、2、4、6 是本用例编译结果。Gluon 的 NVIDIA async_copy.wait_group(num_outstanding) 能在手写流水线中指定等待深度。本实验展示在现有自动流水线上单独改变一个参数的便利性，没有证明此操作在所有前端均无法表达。stage5 比 wait4 快约 1.1%，低于项目预设 3% 门槛。

## 证据及有效范围

- 源码 stage4 与 wait4 的机器指令编码及资源元数据相同。三个 wait 版本在 PTX 中分别出现 cp.async.wait_group 4、2、0。对应 SASS 的 DEPBAR.LE SB0 立即数不同。每个版本从 cuobjdump 提取的 880 个 64 位编码字中，与 wait4 相比均只改变 1 个字。七个实现均无寄存器溢出。
- 独立进程使用两个随机种子，逐元素核对 CPU FP64 矩阵乘法，rtol=1e-4、atol=1e-3。最大绝对误差分别为 0.00026403、0.00025386。每轮 7 个版本 FP32 结果完全一致。
- 复用 E1 的 capture、timed 和 sample。预热后以 CUDA Graph 每次回放 32 次启动，用 CUDA Event 按每组至少约 30 ms 校准，每轮 15 组随机顺序配对。重复使用相同输入，属于热缓存测试。一次测量只覆盖设备运行时间。stage4 对 wait4 的 A/A 偏差中位数为 0.0593% 和 0.0253%。两轮中 wait2 和 wait0 的 15 对样本均慢于 wait4。
- H100 80GB HBM3，Triton 3.6.0，驱动 580.126.20，独立隔离 GPU 2。测试前利用率 0–1%，有其他进程驻留显存。未采集硬件计数器，避免外推到其他 shape、访存模式及设备。

## 复现

在本项目目录结构下执行，覆盖同名输出。读取 [E1 的计时函数](../e1_rope/experiment.py)。

```bash
cd /root/TTGIR-dev/H100/e3_async
export CUDA_VISIBLE_DEVICES=2
python run.py 802
python run.py 913
python analyze.py
diff -u wait4.ttgir wait0.ttgir
```

[首轮原始样本](run_802.json) · [次轮原始样本](run_913.json) · [统计脚本](analyze.py) · [配对统计及 95% bootstrap 区间](summary.csv)。speedup 为每组 wait4 耗时除以当前版本耗时的中位数。相同前缀的 .sass、.ptx、.cubin 可用于逐条检查机器码。
