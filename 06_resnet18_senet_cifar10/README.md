# 06 — ResNet-18 & SE-ResNet-18 on CIFAR-10

## 1. 实验目的
从零实现适配 CIFAR-10 的 ResNet-18，并在每个残差块中加入 Squeeze-and-Excitation (SE) 通道注意力模块做消融对比。两者用同一套训练配方（SGD + CosineAnnealingLR + AMP），看残差连接与 SE 模块在 CIFAR-10 上的精度、训练耗时和推理延迟表现。

## 2. 结构与训练配置
- **CIFAR 3×3 Stem**：去掉 ImageNet 版 ResNet 前端的 `7×7, stride=2` 和 `MaxPool`，换成 `Conv3x3(3 -> 64, stride=1, padding=1) + BN + ReLU`，保留 32×32 空间分辨率。
- **残差主体**：4 个 stage 分别堆叠 `[2, 2, 2, 2]` 个 `BasicBlock`，通道数 `64 -> 128 -> 256 -> 512`，后三个 stage 入口用 `stride=2` 下采样（`32 -> 16 -> 8 -> 4`），最后经 `AdaptiveAvgPool2d(1)` 接 `Linear(512, 10)`。
- **SE 通道注意力**：在每个 `BasicBlock` 第二个 BN 之后、残差相加之前插入 `SEBlock`（`GAP -> Linear(C, max(C/16, 8)) -> ReLU -> Linear(mid, C) -> Sigmoid`），按通道重新加权特征图，共增加 88,064 个参数（约 +0.79%）。

训练配置：SGD（lr=0.1, momentum=0.9, weight_decay=5e-4）、`CosineAnnealingLR`、`batch_size=128`、25 epochs、seed=42、AMP 混合精度，数据增强用 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip`。

## 3. 实验结果

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

| 模型 | 参数量 | 训练轮数 | 最佳测试准确率 | 最终训练准确率 | 最终测试准确率 | 最终 Test Loss | 训练耗时 | 单图推理延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 11,173,962 | 25 | 92.48% (Epoch 25) | 98.37% | 92.48% | 0.2429 | 870.1s | **1.799 ms** |
| SE-ResNet-18 | 11,262,026 | 25 | **93.06%** (Epoch 24) | 99.06% | 93.05% | **0.2250** | 941.3s | 3.401 ms |

> 训练保存的 `checkpoints/resnet18_best.pth` 后续会在 Day 7 (`08_gradcam_and_confusion_analysis`) 直接复用做 Grad-CAM 和混淆矩阵分析。

### 消融对比曲线
![ResNet-18 vs SE-ResNet-18](results/ablation_comparison.png)

### SE-ResNet-18 训练曲线与预测样例
![SE-ResNet-18 Training Curves](results/se_resnet18_training_curves.png)
![SE-ResNet-18 Predictions](results/se_resnet18_sample_predictions.png)

（前 16 张测试图两个模型都全对；右下角那张俯拍绿水船只 ResNet-18 只给了 55% 置信度，SE-ResNet-18 拉到了 91%。）

## 4. 观察与取舍
- **SE 模块的精度收益和隐藏延迟代价**：SE-ResNet-18 参数量只多了 88K（+0.79%），训练总耗时也只慢了 8.2%（941.3s vs 870.1s），前几轮收敛明显更快（第 1 轮 50.25% vs 38.64%，第 4 轮 78.42% vs 66.48%），最终最佳测试准确率高出 **+0.58%**（93.06% vs 92.48%），最终 test loss 从 0.2429 降到 0.2250。不过 batch=1 单图延迟从 1.799 ms 涨到了 3.401 ms（+89.1%）——8 个残差块里每块多了 GAP、两层小全连接、Sigmoid 和逐通道相乘，小 batch 推理时主要是 GPU kernel 启动开销在拖慢速度。
- **和 VGG-11、GoogLeNet 的横向对比**：相比 VGG-11 (BN)（89.23%, 2.194 ms），ResNet-18 精度高 +3.25%，而且单图推理更快（1.799 ms）。不过 25 轮里 ResNet-18 (92.48%) 和 SE-ResNet-18 (93.06%) 都没超过前一次的 GoogLeNet (93.41%)，参数量也接近它的两倍（11.2M vs 5.87M）；换来的是运行效率高得多——ResNet-18 训练只要 870.1s（比 GoogLeNet 的 2496.4s 快约 2.87 倍），单图延迟只有 1.799 ms（快约 3.78 倍）。
- **轮数偏短与后期过拟合**：两个模型前 11 轮在 `lr=0.1` 附近都有明显抖动（第 11 轮 ResNet-18 掉到 73.29%，SE-ResNet-18 掉到 78.36%），到第 17 轮余弦退火压低学习率后才稳步冲高。ResNet-18 一直到最后一轮才刷新最佳精度，说明 25 轮还没完全训透；同时训练准确率已经到 98.37% / 99.06%，Train-Test 差距约 6%，后面加 Mixup / CutMix 或 Label Smoothing 应该还能再降一点泛化误差。

## 5. 运行方式
```bash
# 同时训练 ResNet-18 和 SE-ResNet-18
python 06_resnet18_senet_cifar10/train.py --epochs 25

# 只跑单个模型
python 06_resnet18_senet_cifar10/train.py --model resnet18 --epochs 25
```
