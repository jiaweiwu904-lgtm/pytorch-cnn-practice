# PyTorch Deep Learning & Computer Vision Daily Practice

系统性练手 **PyTorch 深度学习与计算机视觉全栈实战**的 30 天每日提交仓库（4 个递进阶段：经典 CNN 分类 → 现代训练工程与 ViT/ConvNeXt → 语义分割与目标检测 → 自监督/生成模型/工程部署）。每个子项目都包含从零编写的模型定义、RTX 5060 GPU 真实训练脚本、可视化图表与中文实验报告。

## 实验基准总览（持续更新）

![Benchmark Overview](assets/benchmark_overview.png)

| Project | Model | Dataset | Params | Primary Metric | Train Time | Latency (1 img) |
|---|---|---|---:|---:|---:|---:|
| [`01_mlp_mnist`](01_mlp_mnist/README.md) | MNISTMLP (784-512-256-10 + BN + Dropout) | MNIST | 537,354 | **98.58% Acc** | 167.5s | 0.346 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | MNIST | 61,706 | **99.16% Acc** | 182.3s | 0.702 ms |
| [`02_lenet5_mnist`](02_lenet5_mnist/README.md) | LeNet-5 (ReLU+MaxPool) | Fashion-MNIST | 61,706 | **90.79% Acc** | 235.2s | 0.449 ms |

> 实验硬件：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB) · PyTorch `2.14.1+cu130`

## 四阶段 30 天进阶路线

完整每日任务与 GitHub 参考仓库清单见 [ROADMAP.md](ROADMAP.md)：

1. **Stage 1（Day 1 ~ Day 12）— 经典神经网络与 CNN 分类基石**
   - [x] Day 1 (2026-12-27)：`01_mlp_mnist` (98.58%) & `02_lenet5_mnist` (MNIST 99.16% / Fashion-MNIST 90.79%)
   - [ ] Day 2 ~ Day 12：SimpleCNN 消融 → AlexNet → VGG-11 → GoogLeNet → ResNet-18 → DenseNet → MobileNetV2 → SE-Attention → Grad-CAM 可视化 → 迁移学习
2. **Stage 2（Day 13 ~ Day 18）— 现代训练工程与 ViT / ConvNeXt 架构跃迁**
   - [ ] AMP + Mixup/CutMix/Label Smoothing → ConvNeXt-Micro → Vision Transformer (ViT) 从零实现 → Hybrid CNN-ViT → CIFAR-100 细粒度分类 → 知识蒸馏
3. **Stage 3（Day 19 ~ Day 24）— 跳出分类：语义分割与目标检测**
   - [ ] U-Net 宠物语义分割 (Oxford-IIIT Pet) → Dice/CE 损失消融 → FCN vs U-Net → IoU/NMS/mAP 底层实现 → Multi-MNIST 轻量检测器 → Faster R-CNN 迁移微调
4. **Stage 4（Day 25 ~ Day 30）— 自监督学习、生成模型与工程部署**
   - [ ] 去噪自编码器 (DAE) → 变分自编码器 (VAE) → 轻量扩散模型 (Mini-DDPM) → SimCLR 对比学习 → 剪枝/量化/TorchScript 导出 → 30 天全景技术白皮书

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
├── ROADMAP.md                    # 4 阶段 30 天每日进阶任务清单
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

# 3. 刷新多模型对比表与总览图
python scripts/update_benchmark.py
```

## 致谢与精选 GitHub 参考项目
- **经典 CNN**：[yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) · [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification) · [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) · [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)
- **现代视觉骨干**：[lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) · [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) · [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models)
- **分割与检测**：[milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) · [bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch) · [bubbliiiing/faster-rcnn-pytorch](https://github.com/bubbliiiing/faster-rcnn-pytorch) · [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **自监督与生成**：[sthalles/SimCLR](https://github.com/sthalles/SimCLR) · [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) · [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) · [openai/CLIP](https://github.com/openai/CLIP)
