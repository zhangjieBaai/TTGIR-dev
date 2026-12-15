# E5 · 异步拷贝的 SSA 依赖与访存宽度

**结论**　增加显式 token 依赖在本例中没有改变 SM90 机器指令。给拷贝补充合法的连续性信息，1024 行时达到约 1.19× 加速，16384 行时稍慢。Gluon 的 `gl.multiple_of(base, 4)` 生成的机器指令与改写后的版本完全相同。这个结果支持“前端可以复现”，无法据此主张 TTGIR 性能独有。

## 实验设计

每个 CTA 处理一行，4 个 warp 将两个 FP32 输入各拷贝 512 个元素至独立共享区，通过同一个 commit 和 `wait_group(0)` 后相加，输出连续矩阵。只测试完整 tile。所有输入起始地址按 16 字节对齐，实际 stride 是 4 的倍数且至少 512。编译时保留指针对齐信息，动态 stride 作为普通 i32 传入，不做取值特化。这个设置用于模拟编译器无法从 IR 推断出行地址对齐的情况。对于非法 stride，不能直接施加下面的连续性假设。

| 组 | 控制变量 | 指令编码 SHA256 前缀 | SASS 静态 LDGSTS 数量 |
|---|---|---|---:|
| [gluon](gluon.ttgir) | 原始 Gluon 编译 | c7984bdf | 8 |
| [replay](replay.ttgir) | 同一 TTGIR 文件回放 | c7984bdf | 8 |
| [tokens](tokens.ttgir) | commit 显式消费两个 copy 的 token，wait 消费 commit 的 token | c7984bdf | 8 |
| [vec](vec.ttgir) | 只给两条 copy 增加 contiguity = 4 | bd4f8ffb | 2 |
| [both](both.ttgir) | 同时加 token 和 contiguity | bd4f8ffb | 2 |
| [hint](hint.ttgir) | 只在 Gluon 源码里声明行偏移是 4 的倍数 | bd4f8ffb | 2 |

本机 Gluon 公开的 commit 和 wait 接口不接收上述 SSA token。固定组划分与等待数量后，显式依赖边没有带来额外机器操作。连续性提示让 PTX 从 4 字节的 `cp.async.ca` 改为 16 字节的 `cp.async.cg`，同时改变缓存策略。不能将收益全部归于指令数。见 [机器码、资源和 PTX 指令记录](meta.json)。

## GPU 结果

H100 80GB HBM3，Triton 3.6.0，本机 GPU 5。两次新进程各测 15 组随机次序样本，CUDA Graph 每图 32 次发射，GPU Event 计时，每组按最快实现约 20 ms 校准。复用缓冲区，排除编译与分配。下表为每次调用的中位微秒及配对比值中位数。所有性能测试的输入行步长为 528。

| 种子 | 行数 | replay | tokens | vec | hint | replay / vec | replay / tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 501 | 1024 | 2.239 | 2.240 | 1.884 | 1.879 | 1.1886 | 0.9997 |
| 502 | 1024 | 2.245 | 2.245 | 1.871 | 1.864 | 1.1984 | 0.9998 |
| 501 | 16384 | 34.139 | 34.141 | 34.428 | 34.431 | 0.9917 | 0.9999 |
| 502 | 16384 | 34.152 | 34.152 | 34.450 | 34.450 | 0.9913 | 1.0001 |

两轮小矩阵 replay / vec 分别 15/15 胜出，bootstrap 95% 区间为 [1.1871, 1.1893]、[1.1969, 1.2004]。最大 A/A 噪声为 0.056%，按原始 Gluon 与回放的比值偏离 1 的绝对值中位数计算。共享节点有常驻显存，开始时利用率较低。结果仅用于当前形状与设备，未采集硬件计数器。

6 个版本 × 4 个形状 × 2 个种子在 CPU FP32 参考下逐元素完全一致，检查了输出前后两行保护区。另两组仅验证正确性的形状分别为 1 行、stride 512 以及 31 行、stride 516。[种子 501](run_501.json) 和 [种子 502](run_502.json) 保存逐轮时间、数值误差、置信区间和环境快照。

## 复现

下列命令覆盖同名产物。复现前先确认 GPU 5 空闲。

```bash
cd /root/TTGIR-dev/H100/e5_token
CUDA_VISIBLE_DEVICES=5 python run.py 501
CUDA_VISIBLE_DEVICES=5 python run.py 502
```
