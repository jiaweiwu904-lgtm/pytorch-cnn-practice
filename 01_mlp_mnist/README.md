# 01 — MLP on MNIST（多层感知机入门实验）

> 参考仓库：[yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) · [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification)

## 1. 实验目标
从最简单的前馈全连接网络（MLP）切入 PyTorch 训练完整闭环：
- 熟悉 `Dataset` / `DataLoader` 数据加载与标准化（Normalize）
- 理解 `nn.Linear` + `BatchNorm1d` + `ReLU` + `Dropout` 组合的作用
- 掌握 `CrossEntropyLoss`、`Adam` + `CosineAnnealingLR` 与最佳模型保存流程
- 建立基线指标，方便与后续经典 CNN（LeNet-5 等）横向对比参数量与准确率

## 2. 网络结构
输入图像 `(N, 1, 28, 28)` 展平为 784 维向量：

```text
Input (1x28x28)
  -> Flatten (784)
  -> Linear(784 -> 512) -> BatchNorm1d -> ReLU -> Dropout(0.2)
  -> Linear(512 -> 256) -> BatchNorm1d -> ReLU -> Dropout(0.2)
  -> Linear(256 -> 10)
```

总参数量：**537,354**（仅第一层 `784 × 512` 就占了约 40 万参数，体现了全连接层处理图像时参数冗余高的特点）。

## 3. 实验结果

| 指标 | 数值 |
|---|---|
| 硬件环境 | NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0) |
| PyTorch 版本 | `2.14.1+cu130` |
| 训练轮数 / Batch Size | 12 epochs / 128 |
| 优化器 / 学习率调度 | Adam (`lr=1e-3, wd=1e-4`) + CosineAnnealingLR |
| 参数量 | 537,354 |
| 最佳测试集准确率 | **98.58%** (Epoch 11) |
| 最终训练集准确率 | 99.75% |
| 单图推理耗时 | 0.346 ms |

### 训练曲线
![MLP on MNIST Training Curves](results/training_curves.png)

### 测试集预测样例
![MLP on MNIST Sample Predictions](results/sample_predictions.png)

## 4. 学习小结
1. **BatchNorm + Dropout + CosineAnnealingLR** 让 3 层 MLP 在第 1 轮测试集准确率就达到 97.10%，并在第 11 轮稳定收敛至 **98.58%**。
2. **全连接网络的局限**：`Flatten()` 破坏了图像的二维空间邻域关系，且第一层权重与像素数量成正比（53.7 万参数）；下一节的 **LeNet-5** 通过卷积核局部感受野与权值共享，将用不到 1/8 的参数量实现更高准确率。

## 5. 运行方式
```bash
python 01_mlp_mnist/train.py --epochs 12 --batch-size 128 --lr 0.001
```
