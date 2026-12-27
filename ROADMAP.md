# PyTorch 经典神经网络与 CNN 每日实战路线图

本路线图参考 GitHub 高星开源项目编排，每天推进 1 个完整可复现实验（模型实现 + GPU 真实训练 + Loss/Accuracy 曲线与预测可视化 + 实验总结 + Git 提交推送）。

## 参考 GitHub 开源项目
- [yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial)
- [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification)
- [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing)
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)

## 每日任务清单（按顺序逐项完成）

- [x] **Day 1 (2026-12-27) — `01_mlp_mnist` & `02_lenet5_mnist`**：实现 3 层 MLP (MNIST: 98.58%, 537K params) 与经典 LeNet-5 CNN (MNIST: 99.16%, Fashion-MNIST: 90.79%, 61.7K params)，对比全连接网络与卷积网络的参数量及准确率差异。
- [ ] **Day 2 — `03_simple_cnn_fashion_mnist`**：在 Fashion-MNIST 上搭建带 BatchNorm + Dropout + 数据增强的现代卷积网络，并与不含 BN/增强的基线进行消融实验对比。
- [ ] **Day 3 — `04_alexnet_cifar10`**：适配并训练 AlexNet on CIFAR-10，分析大卷积核 vs 32x32 图像适配、Dropout 防止过拟合效果与卷积特征可视化。
- [ ] **Day 4 — `05_vgg11_cifar10`**：从零实现 VGG-11（含 BatchNorm，参考 `kuangliu/pytorch-cifar`），在 CIFAR-10 上训练并验证 3x3 小卷积核堆叠的优势。
- [ ] **Day 5 — `06_googlenet_cifar10`**：实现 Inception 模块与 GoogLeNet on CIFAR-10，理解多尺度并行卷积与 1x1 降维思想。
- [ ] **Day 6 — `07_resnet18_cifar10`**：从零实现 ResNet-18（Residual BasicBlock + Skip Connection），配合 SGD + Momentum + CosineAnnealingLR 冲刺 CIFAR-10 高准确率（>92%）。
- [ ] **Day 7 — `08_densenet_cifar10`**：实现轻量 DenseNet（DenseBlock + Transition）on CIFAR-10，对比特征复用与残差连接的参数效率。
- [ ] **Day 8 — `09_mobilenetv2_cifar10`**：实现深度可分离卷积与 Inverted Residual Block（MobileNetV2）on CIFAR-10，对比轻量化网络的参数量与推理延迟。
- [ ] **Day 9 — `10_senet_attention_cifar10`**：在 ResNet 中引入 SE (Squeeze-and-Excitation) 通道注意力模块，做消融对比验证注意力机制增益。
- [ ] **Day 10 — `11_gradcam_visualization`**：为训练好的 ResNet-18 实现 Grad-CAM 类激活热力图与混淆矩阵分析，直观理解 CNN 关注的图像区域。
- [ ] **Day 11 — `12_transfer_learning_resnet`**：使用 `torchvision` 预训练 ResNet-18 进行迁移学习（冻结特征层 vs 全量微调对比实验）。
- [ ] **Day 12 — `13_benchmark_summary`**：汇总所有已完成模型的 `metrics.json`，自动生成横向对比图表（准确率 vs 参数量 vs 推理耗时）和综合学习报告。
