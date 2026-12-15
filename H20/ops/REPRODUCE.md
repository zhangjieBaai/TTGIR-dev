# H20 复现与数据检查

## 从仓库内的原始记录重建结果表

从仓库根目录进入实验目录。前三条只需 Python 标准库。使用默认的 Python 断言设置，避免用 `python -O` 跳过数据校验。

```bash
cd H20/ops
python summarize.py
python summarize.py --extension
python report.py
```

[基准集](plan.json)与[扩展集](extension.json)分开计数。每份 `selection.json` 保存候选的原始计时、无效配置和胜者。各阶段的 JSON 保存微秒样本、编译产物信息及运行参数。汇总时校验每个窗口、计时中位数、调优选择、种子、原始 TTGIR 哈希及原样回放的 SASS 哈希。复测还核对改写哈希与筛选时的记录。

## 核对改写内容

本机用 `/opt/triton` 的 Triton 3.7.1、PyTorch 2.13.0+cu130、驱动 570.158.01 和一张 NVIDIA H20。环境脚本指定 GPU 0 和 cuobjdump 的路径，其他机器按安装目录修改。首次准备源码需要访问 GitHub，之后可以复用 `.cache`。

```bash
source ../e16_fla/env.sh
python prepare.py
CUDA_VISIBLE_DEVICES="" python verify.py
CUDA_VISIBLE_DEVICES="" python verify.py --extension
CUDA_VISIBLE_DEVICES="" python dense.py --report
CUDA_VISIBLE_DEVICES="" python cross_norm.py --report
```

[源码提取](prepare.py)从[清单](../../public_baselines/baselines.csv)锁定提交与 SHA-256，提取函数及需要的辅助代码，跳过包初始化和上游自动调参装饰器。FLA 的 exp2 使用 FP32 `tl.math.exp2`，Liger 的常量与辅助函数见脚本。调优列表、入口及提取后源码的哈希见 [sources.json](sources.json)。[verify.py](verify.py) 用 PyTorch meta 张量重建参数和 grid，逐个重建所有改写、检查哈希与已存 diff。代码依赖对应版本的 TTGIR 文本结构。

每组独立复测保留可读差异。例如在原始文件旁生成一份优化后的 TTGIR，可以执行以下命令。

```bash
mkdir -p work
d=state/2x4096x32x4x64x128x256
patch -s -o work/selected.ttgir "$d/parent.ttgir" < "$d/selected.diff"
```

编译时沿用同目录 `selection.json` 中配置最后两项的 num_warps 和 num_stages。加载文件后传递原内核的运行时参数，去掉 constexpr。调用方式见 [trial.py](trial.py)。常量传播不会改变文件 ABI，但会限制其有效参数范围。只能在相同形状、布局、步长、dtype、标量值、无别名假设和启动配置下使用这些产物。

## 在 H20 上重新测量

建议在干净的输出目录重跑，保留现有记录。脚本在记录已存在时默认跳过对应步骤。原始 IR 带绝对源码位置，因此换目录或换编译器后需要重新调优、冻结和测量。可从仓库根目录复制代码和清单到临时目录。以下命令不会覆盖仓库中的样本。

```bash
dst=$(mktemp -d)
mkdir -p "$dst/H20/ops" "$dst/H20/e16_fla" "$dst/public_baselines"
cp H20/ops/*.py H20/ops/{choices,plan,extension}.json "$dst/H20/ops/"
cp H20/e16_fla/env.sh "$dst/H20/e16_fla/"
cp public_baselines/baselines.csv "$dst/public_baselines/"
cd "$dst/H20/ops"
source ../e16_fla/env.sh
python prepare.py
python bench.py
for seed in 801 802; do python trial.py "$seed"; done
for seed in 811 812; do python trial.py "$seed" scan delta rms state --suite control; done
for seed in 821 822; do python trial.py "$seed" bmm state --suite drain; done
for seed in 831 832; do python trial.py "$seed" passing --suite dynamic; done
python edges.py
ops=(passing rms delta scan bmm wy qk state merge)
python confirm.py tune "${ops[@]}"
for seed in 841 842; do
    for op in "${ops[@]}"; do python confirm.py check "$op" --seed "$seed"; done
done
python extension.py
for seed in 861 862; do python trial.py "$seed" state --suite scales; done
python dense.py
python state_pass.py --cuda
python remainder.py
python cross_norm.py
python summarize.py
python summarize.py --extension
python report.py
CUDA_VISIBLE_DEVICES="" python verify.py
CUDA_VISIBLE_DEVICES="" python verify.py --extension
```

首次编译会消耗额外时间，建议独占 GPU，依次执行。新调优胜者可能改变分块、流水线或 IR 模式，若改写前提未满足，脚本会拒绝该模式。复现历史结果可直接使用仓库内样本和离线校验。
