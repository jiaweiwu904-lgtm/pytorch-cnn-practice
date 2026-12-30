# 05 — GoogLeNet (Inception) on CIFAR-10

## 1. 实验目的
从零实现 GoogLeNet 的 Inception 模块，继续在 CIFAR-10 上训练，和昨天单路堆叠 3×3 卷积的 VGG-11 (BN) 做对比。主要看两件事：
- 同一层里并行走 `1×1`、`3×3`、`5×5` 卷积和 `3×3 MaxPool`，最后在通道维拼接
- 在 `3×3` 和 `5×5` 卷积前先接 `1×1` 卷积压通道，看看参数量能省多少、精度和推理延迟怎么变化

## 2. 结构与训练配置
原版 ImageNet 前端的 `7×7, stride=2` 和池化会把 32×32 小图压得太快，所以改成单个 `Conv3x3(3 -> 192)`；另外每层卷积都加了 BatchNorm，也就省掉了原版的两个辅助分类头（auxiliary classifiers）。

```text
Input (3x32x32)
  -> Conv3x3(192) -> Inception(3a, 3b) -> MaxPool(2)       # 16x16, 480ch
  -> Inception(4a, 4b, 4c, 4d, 4e)     -> MaxPool(2)       # 8x8,   832ch
  -> Inception(5a, 5b) -> AdaptiveAvgPool(1) -> Dropout(0.2) -> Linear(10)
```

每个 Inception 块有 4 条并行支路（均带 BN）：
- 分支 1：`1×1 Conv`
- 分支 2：`1×1 Conv -> 3×3 Conv`
- 分支 3：`1×1 Conv -> 5×5 Conv`
- 分支 4：`3×3 MaxPool(s=1, p=1) -> 1×1 Conv`

训练配置：SGD（lr=0.05, momentum=0.9, weight_decay=5e-4）、`CosineAnnealingLR`、`batch_size=128`、25 epochs、seed=42、AMP 混合精度，增强用 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip`。

## 3. 实验结果

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

| 模型 | 参数量 | 训练轮数 | 最佳测试准确率 | 最终训练准确率 | 最终测试准确率 | 最终 Test Loss | 训练耗时 | 单图推理延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GoogLeNet (Inception + BN) | 5,871,914 | 25 | **93.41%** (Epoch 23) | 99.82% | 93.34% | **0.2339** | 2496.4s | 6.803 ms |

### 训练曲线与预测样例
![GoogLeNet Training Curves](results/training_curves.png)
![GoogLeNet Predictions](results/sample_predictions.png)

（前 16 张测试图全部答对，包括昨天 VGG-11 判错的那辆偏高的深蓝汽车，这次以 99% 置信度预测成了 automobile；置信度最低的一张是俯拍绿水船只，预测为 ship 89%。）

## 4. 观察与取舍
- **参数更少、精度更高**：参数量 5.87M，比昨天的 VGG-11 (BN)（9.23M）少了约 36.4%（3.36M）；最佳测试准确率达到 **93.41%**（+4.18%），最终 test loss 从 0.3501 降到 0.2339。不过今天把学习率从 0.01 调到了 0.05、多跑了 1 轮（25 vs 24），所以提升不全来自 Inception 结构本身。
- **前期抖动明显**：lr=0.05 配上较大的 batch 梯度波动，前 10 轮测试指标震荡挺厉害——比如第 2 轮 test loss 反弹到 1.3754，第 10 轮准确率从 84.92% 掉回 81.19%（loss 0.6142）。直到第 16 轮之后余弦退火把学习率压到 0.017 以下，曲线才稳步收敛。
- **训练和推理开销大得多**：虽然参数量少了三分之一，但 9 个 Inception 块里每块都有 4 条并行分支和频繁的 `torch.cat`，加上 `cudnn.deterministic=True`，总训练耗时拉长到 2496.4s（约 41.6 分钟，平均每轮 ~100s，接近 VGG-11 的 2.9 倍）；batch=1 单图延迟 6.803 ms，是 VGG-11 (2.194 ms) 的 3.1 倍。另外最后训练准确率到了 99.82%，Train-Test 差距 6.48%，说明只靠 Dropout(0.2) 和基础翻转裁剪还是有明显过拟合。

## 5. 运行方式
```bash
python 05_googlenet_cifar10/train.py --epochs 25
```
