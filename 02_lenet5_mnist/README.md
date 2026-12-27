# 02 — LeNet-5 on MNIST & Fashion-MNIST（经典卷积神经网络入门）

> 参考仓库：[WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) · [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification)
> 原始论文：Y. LeCun et al., *Gradient-Based Learning Applied to Document Recognition*, IEEE 1998.

## 1. 实验目标
实现深度学习历史上最具代表性的卷积神经网络 **LeNet-5**，分别在 **MNIST** 与更具挑战性的 **Fashion-MNIST** 上实跑训练，并直观对比卷积网络与全连接网络（01_mlp_mnist）的差异：
- 理解卷积层（`Conv2d`）的**局部感受野**与**权值共享**如何大幅压缩参数量
- 理解池化层（`MaxPool2d` / `AvgPool2d`）在下采样与平移不变性中的作用
- 观察模型从手写数字（MNIST）迁移到服饰分类（Fashion-MNIST）时的泛化表现差异

## 2. 网络结构
在第一层卷积加入 `padding=2`，将 28×28 图像对齐原论文 32×32 特征流：

```text
Input (1x28x28)
  -> Conv2d(1 -> 6, kernel=5, padding=2) -> ReLU -> MaxPool2d(2)   # (6, 14, 14)
  -> Conv2d(6 -> 16, kernel=5, padding=0) -> ReLU -> MaxPool2d(2)  # (16, 5, 5)
  -> Flatten (400)
  -> Linear(400 -> 120) -> ReLU
  -> Linear(120 -> 84)  -> ReLU
  -> Linear(84 -> 10)
```

总参数量仅 **61,706**（约 61.7K），不到 3 层 MLP（537,354）的 **1/8**。

## 3. 实验结果

| 数据集 | 激活/池化变体 | 训练轮数 | 参数量 | 最佳测试准确率 | 最终训练准确率 | 单图推理耗时 |
|---|---|---:|---:|---:|---:|---:|
| **MNIST** | ReLU + MaxPool | 12 | 61,706 | **99.16%** (Epoch 10) | 99.87% | 0.702 ms |
| **Fashion-MNIST** | ReLU + MaxPool | 15 | 61,706 | **90.79%** (Epoch 15) | 93.76% | 0.449 ms |

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

### MNIST 训练曲线与预测样例
![LeNet-5 on MNIST Training Curves](results/mnist_training_curves.png)
![LeNet-5 on MNIST Sample Predictions](results/mnist_sample_predictions.png)

### Fashion-MNIST 训练曲线与预测样例
![LeNet-5 on Fashion-MNIST Training Curves](results/fashion_mnist_training_curves.png)
![LeNet-5 on Fashion-MNIST Sample Predictions](results/fashion_mnist_sample_predictions.png)

## 4. 与 MLP 对比分析
1. **更少参数、更高精度**：在 MNIST 上，LeNet-5 仅用 **11.5% 的参数量**（61.7K vs 537.4K），就将测试准确率从 98.58% 提升到 **99.16%**，错误率直接下降了 **40.8%**（1.42% → 0.84%）。
2. **Fashion-MNIST 暴露的瓶颈**：由于服饰纹理比手写数字复杂得多，基础 LeNet-5 没有 BatchNorm、Dropout 与数据增强，且通道数较窄（6 → 16），在第 15 轮测试准确率停在 **90.79%**（训练集 93.76%，已出现一定过拟合），为 Day 2 的现代 CNN + 正则化/数据增强消融实验留下明确改进方向。

## 5. 运行方式
```bash
# MNIST
python 02_lenet5_mnist/train.py --dataset mnist --epochs 12

# Fashion-MNIST
python 02_lenet5_mnist/train.py --dataset fashion_mnist --epochs 15

# 如需体验 1998 原版 Tanh + AvgPool
python 02_lenet5_mnist/train.py --dataset mnist --classic --epochs 12
```
