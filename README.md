# PyTorch Deep Learning & Computer Vision Daily Practice

日常练手 **PyTorch 深度学习与计算机视觉**的 **20 天每日提交仓库（2026-12-27 ~ 2027-01-15）**，分 4 个阶段推进：经典 CNN 分类 → 现代训练技巧与 ViT/ConvNeXt → 语义分割与目标检测 → 自监督/生成模型/导出部署。每个子项目都包含手写模型定义、RTX 5060 GPU 实跑脚本、结果图表和中文实验记录。

## 实验基准总览（持续更新）

![Benchmark Overview](assets/benchmark_overview.png)

| Project | Model | Dataset | Params | Primary Metric | Train Time | Latency (1 img) |
|---|---|---|---:|---:|---:|---:|
| [`01_mlp_mnist`](01_mlp_mnist/README.md) | MNISTMLP (784-512-256-10 + BN + Dropout) | MNIST | 537,354 | **98.58% Acc** | 167.5s | 0.346 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | MNIST | 61,706 | **99.16% Acc** | 182.3s | 0.702 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | Fashion-MNIST | 61,706 | **90.79% Acc** | 235.2s | 0.449 ms |
| [`03_modern_cnn_ablation_fmnist`](03_modern_cnn_ablation_fmnist/README.md) | Baseline SimpleCNN | Fashion-MNIST | 436,586 | **92.89% Acc** | 501.8s | 1.368 ms |
| [`03_modern_cnn_ablation_fmnist`](03_modern_cnn_ablation_fmnist/README.md) | ModernCNN (BN+Dropout+Aug) | Fashion-MNIST | 436,906 | **93.69% Acc** | 715.9s | 1.779 ms |
| [`04_alexnet_vs_vgg11_cifar10`](04_alexnet_vs_vgg11_cifar10/README.md) | AlexNet (CIFAR) | CIFAR-10 | 7,176,522 | **84.64% Acc** | 842.9s | 1.503 ms |
| [`04_alexnet_vs_vgg11_cifar10`](04_alexnet_vs_vgg11_cifar10/README.md) | VGG-11 (BN) | CIFAR-10 | 9,228,362 | **89.23% Acc** | 851.4s | 2.194 ms |
| [`05_googlenet_cifar10`](05_googlenet_cifar10/README.md) | GoogLeNet (Inception v1 + BN) | CIFAR-10 | 5,871,914 | **93.41% Acc** | 2496.4s | 6.803 ms |
| [`06_resnet18_senet_cifar10`](06_resnet18_senet_cifar10/README.md) | ResNet-18 | CIFAR-10 | 11,173,962 | **92.48% Acc** | 870.1s | 1.799 ms |
| [`06_resnet18_senet_cifar10`](06_resnet18_senet_cifar10/README.md) | SE-ResNet-18 | CIFAR-10 | 11,262,026 | **93.06% Acc** | 941.3s | 3.401 ms |
| [`07_densenet_vs_mobilenetv2_cifar10`](07_densenet_vs_mobilenetv2_cifar10/README.md) | DenseNet-CIFAR (k=12) | CIFAR-10 | 1,000,618 | **92.18% Acc** | 1605.7s | 16.023 ms |
| [`07_densenet_vs_mobilenetv2_cifar10`](07_densenet_vs_mobilenetv2_cifar10/README.md) | MobileNetV2 (CIFAR) | CIFAR-10 | 2,236,682 | **91.46% Acc** | 1001.6s | 4.079 ms |
| [`08_gradcam_and_confusion_analysis`](08_gradcam_and_confusion_analysis/README.md) | ResNet-18 (Grad-CAM Analysis) | CIFAR-10 | 11,173,962 | **92.48% Acc** | 0.0s | 1.596 ms |

> 实验硬件：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) · PyTorch `2.14.1+cu130`

## 四阶段 20 天进阶路线（12/27 ~ 01/15）

完整每日任务与 GitHub 参考仓库清单见 [ROADMAP.md](ROADMAP.md)：

1. **Stage 1（Day 1 ~ Day 8 · 12/27 ~ 01/03）— 经典神经网络与 CNN 分类基石**
   - [x] Day 1 (12/27)：`01_mlp_mnist` (98.58%) & `02_lenet5_mnist` (MNIST 99.16% / Fashion-MNIST 90.79%)
   - [x] Day 2 (12/28)：`03_modern_cnn_ablation_fmnist` (Baseline 92.89% → ModernCNN 93.69%，gap 7.11% → 0.63%)
   - [x] Day 3 (12/29)：`04_alexnet_vs_vgg11_cifar10` (AlexNet 84.64% → VGG-11 BN 89.23%，+4.59%)
   - [x] Day 4 (12/30)：`05_googlenet_cifar10` (GoogLeNet 93.41%，5.87M 参数，比 VGG-11 少 36.4%，但延迟 6.803 ms)
   - [x] Day 5 (01/01)：`06_resnet18_senet_cifar10` (ResNet-18 92.48% / 1.799 ms → SE-ResNet-18 93.06% / 3.401 ms，+0.58%)
   - [x] Day 6 (01/02)：`07_densenet_vs_mobilenetv2_cifar10` (DenseNet 1.00M 92.18% / 16.023 ms vs MobileNetV2 2.24M 91.46% / 4.079 ms)
   - [x] Day 7 (01/02)：`08_gradcam_and_confusion_analysis` (复用 ResNet-18 92.48%，automobile 97.1% / cat 82.7%，cat↔dog 占 19.3% 错误)
   - [ ] Day 8：迁移学习与 Stage 1 汇总
2. **Stage 2（Day 9 ~ Day 12 · 01/04 ~ 01/07）— 现代训练技巧与 ViT / ConvNeXt**
   - [ ] AMP + Mixup/CutMix/Label Smoothing → ConvNeXt-Micro → ViT vs Hybrid CNN-ViT → CIFAR-100 细粒度与知识蒸馏
3. **Stage 3（Day 13 ~ Day 16 · 01/08 ~ 01/11）— 跳出分类：语义分割与目标检测**
   - [ ] U-Net 宠物语义分割 (Oxford-IIIT Pet) → FCN vs U-Net 与 Dice/CE 损失消融 → IoU/NMS/mAP + Multi-MNIST 检测器 → Faster R-CNN 微调
4. **Stage 4（Day 17 ~ Day 20 · 01/12 ~ 01/15）— 自监督学习、生成模型与导出部署**
   - [ ] DAE vs VAE → 轻量扩散模型 (Mini-DDPM) → SimCLR 对比学习 + 剪枝/量化/TorchScript 导出 → 20 天汇总报告

## 目录结构

```text
pytorch-cnn-practice/
├── common/
│   └── utils.py                  # 通用随机种子、训练/评估循环、画图、延迟测速、JSON 记录
├── scripts/
│   └── update_benchmark.py       # 自动汇总全部 metrics.json 并刷新对比图表
├── 01_mlp_mnist/                 # Day 1: 3 层 MLP (MNIST)
├── 02_lenet5_mnist/              # Day 1: 经典 LeNet-5 (MNIST & Fashion-MNIST)
├── 03_modern_cnn_ablation_fmnist/ # Day 2: Baseline vs ModernCNN 消融 (Fashion-MNIST)
├── 04_alexnet_vs_vgg11_cifar10/  # Day 3: AlexNet vs VGG-11 (BN) 对比 (CIFAR-10)
├── 05_googlenet_cifar10/         # Day 4: GoogLeNet Inception (CIFAR-10)
├── 06_resnet18_senet_cifar10/    # Day 5: ResNet-18 vs SE-ResNet-18 消融 (CIFAR-10)
├── 07_densenet_vs_mobilenetv2_cifar10/ # Day 6: DenseNet vs MobileNetV2 轻量化对比 (CIFAR-10)
├── 08_gradcam_and_confusion_analysis/  # Day 7: ResNet-18 Grad-CAM 热力图与混淆矩阵分析 (CIFAR-10)
├── assets/
│   └── benchmark_overview.png    # 横向对比总览图
├── ROADMAP.md                    # 4 阶段 20 天每日进阶任务清单（12/27 ~ 01/15）
└── requirements.txt
```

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
python 03_modern_cnn_ablation_fmnist/train.py --epochs 20
python 04_alexnet_vs_vgg11_cifar10/train.py --epochs 24
python 05_googlenet_cifar10/train.py --epochs 25
python 06_resnet18_senet_cifar10/train.py --epochs 25
python 07_densenet_vs_mobilenetv2_cifar10/train.py --epochs 25
python 08_gradcam_and_confusion_analysis/train.py

# 3. 刷新多模型对比表与总览图
python scripts/update_benchmark.py
```

## 致谢与精选 GitHub 参考项目
- **经典 CNN**：[yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) · [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification) · [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) · [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)
- **现代视觉骨干**：[lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) · [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) · [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)
- **分割与检测**：[milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) · [bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch) · [bubbliiiing/faster-rcnn-pytorch](https://github.com/bubbliiiing/faster-rcnn-pytorch) · [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **自监督与生成**：[sthalles/SimCLR](https://github.com/sthalles/SimCLR) · [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) · [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) · [openai/CLIP](https://github.com/openai/CLIP)
