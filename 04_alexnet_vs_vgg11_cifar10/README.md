# 04 — AlexNet vs VGG-11 (BN) on CIFAR-10

## 1. 实验目的
前两天练的都是灰度单通道的 MNIST / Fashion-MNIST，今天切到彩色三通道的 CIFAR-10（32×32），用同样的训练配置对比两个经典 CNN：
- AlexNet（CIFAR 适配版）：前两层用 5×5 卷积核，后接三层大尺寸全连接头（Dropout 0.5），不加 BatchNorm
- VGG-11 (BN)：全程堆 3×3 小卷积核并加 BatchNorm，5 次下采样到 1×1 后直接接一层 `Linear(512, 10)`

## 2. 结构与训练配置
原版 ImageNet AlexNet 第一层是 `11×11, stride=4`，直接喂 32×32 图会把特征图压没，所以改成常见的小图版本：
- `AlexNetCIFAR`：`Conv5x5(64) -> Pool -> Conv5x5(192) -> Pool -> Conv3x3(384, 256, 256) -> Pool (4x4)`，再接 `4096 -> 1024 -> 512 -> 10`（Dropout 0.5）
- `VGG11BN`：按 `[64, M, 128, M, 256, 256, M, 512, 512, M, 512, 512, M]` 搭建，5 次 `MaxPool(2)` 把 32×32 降到 1×1，分类头只需 `Linear(512, 10)`

参数分布差别很明显：
- AlexNet 总参数 7,176,522，卷积部分 2,451,264（34.2%），全连接头占了 4,725,258（65.8%）
- VGG-11 (BN) 总参数 9,228,362，卷积部分 9,223,232（99.9%），分类头只有 5,130（0.1%）

训练超参统一为：SGD（lr=0.01, momentum=0.9, weight_decay=5e-4）、`CosineAnnealingLR`、`batch_size=128`、24 epochs、seed=42、AMP 混合精度，数据增强用 `RandomCrop(32, padding=4)` + `RandomHorizontalFlip`。

## 3. 实验结果

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

| 模型 | 参数量 | 训练轮数 | 最佳测试准确率 | 最终训练准确率 | 最终测试准确率 | 最终 Test Loss | 训练耗时 | 单图推理延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AlexNet (CIFAR) | 7,176,522 | 24 | 84.64% (Epoch 23) | 87.46% | 84.63% | 0.4577 | 842.9s | 1.503 ms |
| VGG-11 (BN) | 9,228,362 | 24 | **89.23%** (Epoch 23) | 96.60% | 89.18% | **0.3501** | 851.4s | 2.194 ms |

### 模型对比曲线
![AlexNet vs VGG-11 Comparison](results/model_comparison.png)

### VGG-11 (BN) 训练曲线与预测样例
![VGG-11 Training Curves](results/vgg11_training_curves.png)
![VGG-11 Predictions](results/vgg11_sample_predictions.png)

（前 16 张测试图对了 15 张，唯一判错的是一辆偏高的深蓝汽车，以 64% 置信度预测成了 truck。）

## 4. 观察与取舍
- **收敛速度与精度**：第 1 个 epoch VGG-11 (BN) 测试准确率就到了 60.57%，AlexNet 只有 31.71%；24 轮下来 VGG-11 (BN) 最佳 89.23%，比 AlexNet 的 84.64% 高出 +4.59%。不过这里没拆开变量，VGG-11 同时多了 BN 和更深的 3×3 卷积，AlexNet 则是无 BN + 全连接头 Dropout 0.5，所以差距不能全算在卷积核大小头上。
- **过拟合情况**：VGG-11 (BN) 没有加 Dropout，到最后训练准确率拉到 96.60%，Train-Test 差距 7.42%（但 test loss 仍在缓慢下降到 0.3501）；AlexNet 有两层 Dropout(0.5)，最终 gap 只有 2.83%（87.46% vs 84.63%）。
- **算力与延迟**：两者训练耗时几乎一样（851.4s vs 842.9s，约 35s/epoch），说明 Windows 下 `num_workers=0` 时 CPU 取数和增强仍是主要瓶颈。batch=1 单图推理延迟 VGG-11 (BN) 为 2.194 ms，比 AlexNet 的 1.503 ms 慢了约 46%。

## 5. 运行方式
```bash
# 同时训练 AlexNet 与 VGG-11 (BN)
python 04_alexnet_vs_vgg11_cifar10/train.py --epochs 24

# 单独训练其中一个模型
python 04_alexnet_vs_vgg11_cifar10/train.py --model vgg11 --epochs 24
```
