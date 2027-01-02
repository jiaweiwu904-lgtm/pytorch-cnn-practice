# 07 — DenseNet vs MobileNetV2 轻量化对比（CIFAR-10）

## 1. 实验目的
前一天 ResNet-18 参数量有 11.17M。这次换两种主打轻量化/参数效率的结构在 CIFAR-10 上同条件训练，对比参数量、测试准确率和推理延迟（含 batch=1 与 batch=64）：
- DenseNet-CIFAR：每层只新增 `k=12` 通道，通过通道拼接复用前面各层特征，配合 1×1 Bottleneck 与 Transition 压缩把参数控制在 1M 左右。
- MobileNetV2：用深度可分离卷积（Depthwise 3×3 + Pointwise 1×1）和倒残差线性瓶颈（Inverted Residual），大幅压缩乘加运算量。

## 2. 结构与训练配置
- **DenseNet-CIFAR**：`Conv3x3(24)` 前端 + 4 个 DenseBlock `(6, 12, 24, 16)` + 3 个 Transition 层（`reduction=0.5` + `AvgPool2d(2)`），采用 `BN-ReLU-Conv` 预激活顺序。
- **MobileNetV2 (CIFAR)**：针对 32×32 小图把 `stem` 和前两段倒残差步长改为 1，只在 3 个阶段做 `stride=2` 下采样，最后接 `Conv1x1(320 -> 1280) + GAP + Dropout(0.2) + Linear(10)`；每个倒残差块的 1×1 降维投影后不加 ReLU（Linear Bottleneck）。

训练超参统一为：SGD（lr=0.05, momentum=0.9, weight_decay=5e-4）、`CosineAnnealingLR`、`batch_size=128`、25 epochs、seed=42、AMP 混合精度，数据增强用 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip`。

## 3. 实验结果

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

| 模型 | 参数量 | 训练轮数 | 最佳测试准确率 | 最终训练准确率 | 最终测试准确率 | 最终 Test Loss | 训练耗时 | 单图延迟 (b=1) | 批量延迟 (b=64) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DenseNet-CIFAR (k=12) | 1,000,618 | 25 | **92.18%** (Epoch 24) | 98.36% | 92.02% | **0.2629** | 1605.7s | 16.023 ms | 18.183 ms |
| MobileNetV2 (CIFAR) | 2,236,682 | 25 | 91.46% (Epoch 25) | 96.38% | 91.46% | 0.2679 | **1001.6s** | **4.079 ms** | **11.287 ms** |

### 效率与精度对比图
![Efficiency Comparison](results/efficiency_comparison.png)

### 训练曲线与预测样例
![DenseNet Curves](results/densenet_training_curves.png)
![MobileNetV2 Curves](results/mobilenetv2_training_curves.png)
![DenseNet Predictions](results/densenet_sample_predictions.png)
![MobileNetV2 Predictions](results/mobilenetv2_sample_predictions.png)

（前 16 张测试图里，DenseNet 对了 14 张，错把一张港口游艇判成 automobile 65%、一张停机坪客机判成 ship 88%；MobileNetV2 对了 15 张，只把那张游艇判成了 automobile 60%。）

## 4. 观察与取舍
- **参数效率**：DenseNet 只用了 **1.00M** 参数（不到昨天 11.17M ResNet-18 的 1/11，也不到 MobileNetV2 的一半），就拿到 **92.18%** 测试准确率，只比 ResNet-18（92.48%）低 0.30%，比 MobileNetV2（91.46%）高出 +0.72%。
- **参数少不等于推理快**：DenseNet 有 58 个 Bottleneck、总深度过百层，加上每层一次 `torch.cat` 通道拼接，在 GPU 上受限于大量小算子启动和显存读写——单图延迟高达 **16.023 ms**（几乎是 ResNet-18 1.799 ms 的 8.9 倍、MobileNetV2 4.079 ms 的 3.9 倍），训练也多花了 60% 时间（1605.7s vs 1001.6s）。把 batch 从 1 扩到 64 时，DenseNet 延迟只增加了 2.16 ms（16.023 → 18.183 ms），说明单图场景基本全耗在 kernel launch 上。
- **MobileNetV2 的表现与局限**：MobileNetV2 在 b=1（4.079 ms）和 b=64（11.287 ms，折合 0.176 ms/图）上都明显快于 DenseNet，不过在 RTX 5060 上跑 batch=1 仍比结构规整的 ResNet-18 慢一倍多，Depthwise 卷积的优势更偏移动端 CPU/NPU 和大批量吞吐。另外 MobileNetV2 第 25 轮才刚创最佳成绩（91.46%），如果拉长到 40~50 epochs 应该还能再涨一点。

## 5. 运行方式
```bash
# 同时训练 DenseNet 和 MobileNetV2
python 07_densenet_vs_mobilenetv2_cifar10/train.py --epochs 25

# 单独训练其中一个
python 07_densenet_vs_mobilenetv2_cifar10/train.py --model densenet --epochs 25
```
