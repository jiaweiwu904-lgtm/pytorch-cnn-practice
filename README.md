# PyTorch Classic Neural Networks & CNN Practice

系统性练手 **PyTorch 深度学习与经典卷积神经网络（CNN）训练** 的每日实战仓库。每个子项目都包含从零编写的模型定义、可复现的 GPU 训练脚本、真实训练曲线/预测样例图与实验对比分析，持续按日迭代更新。

## 实验基准总览（持续更新）

![Benchmark Overview](assets/benchmark_overview.png)

| Project | Model | Dataset | Params | Best Test Acc | Train Time | Latency (1 img) |
|---|---|---|---:|---:|---:|---:|
| [`01_mlp_mnist`](01_mlp_mnist/README.md) | MNISTMLP (784-512-256-10 + BN + Dropout) | MNIST | 537,354 | **98.58%** | 167.5s | 0.346 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | MNIST | 61,706 | **99.16%** | 182.3s | 0.702 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | Fashion-MNIST | 61,706 | **90.79%** | 235.2s | 0.449 ms |

> 实验硬件：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) · PyTorch `2.14.1+cu130`

## 目录结构

```text
pytorch-cnn-practice/
├── common/
│   └── utils.py                  # 通用随机种子、训练/评估循环、画图、延迟测速、JSON 记录
├── scripts/
│   └── update_benchmark.py       # 自动汇总全部 metrics.json 并刷新对比图表
├── 01_mlp_mnist/                 # Day 1: 3 层 MLP (MNIST)
├── 02_lenet5_mnist/              # Day 1: 经典 LeNet-5 (MNIST & Fashion-MNIST)
├── assets/
│   └── benchmark_overview.png    # 横向对比总览图
├── ROADMAP.md                    # 每日进阶任务清单（Day 1 ~ Day 12）
└── requirements.txt
```

## 每日学习与提交进度

完整 12 天进阶计划见 [ROADMAP.md](ROADMAP.md)：
- [x] **Day 1 (2026-12-27)**：`01_mlp_mnist` (98.58%) & `02_lenet5_mnist` (MNIST 99.16% / Fashion-MNIST 90.79%)
- [ ] **Day 2**：`03_simple_cnn_fashion_mnist`（现代 CNN + BatchNorm/Dropout/数据增强消融实验）
- [ ] **Day 3**：`04_alexnet_cifar10`（AlexNet on CIFAR-10）
- [ ] **Day 4**：`05_vgg11_cifar10`（VGG-11 + BN on CIFAR-10）
- [ ] **Day 5**：`06_googlenet_cifar10`（Inception / GoogLeNet on CIFAR-10）
- [ ] **Day 6**：`07_resnet18_cifar10`（ResNet-18 残差网络 on CIFAR-10）
- [ ] **Day 7+**：DenseNet、MobileNetV2、SE-Attention、Grad-CAM 可视化、迁移学习与全模型综合评测

## 快速运行

```bash
# 1. 创建环境并安装依赖（RTX 50 系列建议 cu128/cu130）
python -m venv .venv
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 2. 运行单个实验
python 01_mlp_mnist/train.py --epochs 12
python 02_lenet5_mnist/train.py --dataset mnist --epochs 12
python 02_lenet5_mnist/train.py --dataset fashion_mnist --epochs 15

# 3. 刷新多模型对比表与总览图
python scripts/update_benchmark.py
```

## 致谢与参考开源项目
- [yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) — PyTorch 经典极简入门教程
- [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification) — MLP → LeNet → AlexNet → VGG → ResNet 循序渐进图像分类实践
- [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) — 经典 CNN 与视觉模型 PyTorch 逐行实现
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) — CIFAR-10 经典视觉骨干网络基准实现
