# PyTorch 深度学习与计算机视觉 30 天进阶实战路线图

本路线图采用 **4 阶段螺旋上升设计**（从经典 CNN 分类 → 现代训练工程与 ViT/ConvNeXt → 语义分割与目标检测 → 自监督/生成模型/工程部署），兼顾**跨度平滑**与**学习主动性**。每天自动推进 1 个完整可复现实验（从零实现 + RTX 5060 实跑训练 + 曲线与结果可视化 + 中文实验报告 + GitHub 提交）。

---

## 精选 GitHub 参考项目库

### Stage 1：经典神经网络与 CNN 基石
- [yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) — PyTorch 极简入门教程（MLP / CNN / ResNet）
- [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification) — MLP → LeNet → AlexNet → VGG → ResNet 循序渐进实战
- [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) — 经典 CV 骨干网络与检测/分割 PyTorch 逐行复现
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) — CIFAR-10 经典视觉模型高精度基准集合

### Stage 2：现代训练工程与 ViT / ConvNeXt 架构跃迁
- [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) — 最简洁清晰的 Vision Transformer 及变体 PyTorch 实现
- [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) — Meta 官方 ConvNeXt（现代化纯卷积网络）
- [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`timm`) — 工业界标准图像模型库与现代训练配方

### Stage 3：跳出分类——语义分割与目标检测
- [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) — 经典高星 PyTorch U-Net 语义分割实现
- [bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch) & [bubbliiiing/faster-rcnn-pytorch](https://github.com/bubbliiiing/faster-rcnn-pytorch) — 面向学习者的分割与检测实战框架
- [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) — 工业界主流 YOLO 目标检测与实例分割框架

### Stage 4：自监督学习、生成模型与工程部署
- [sthalles/SimCLR](https://github.com/sthalles/SimCLR) — 对比学习自监督表征 PyTorch 实现
- [AntixK/PyTorch-VAE](https://github.com/AntixK/PyTorch-VAE) — 可复现的变分自编码器（VAE）系列实现
- [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) — 清晰的去噪扩散模型（DDPM）PyTorch 实现
- [openai/CLIP](https://github.com/openai/CLIP) — 视觉-语言跨模态对比预训练框架

---

## Stage 1：经典神经网络与 CNN 分类基石（Day 1 ~ Day 12）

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
- [ ] **Day 12 — `13_stage1_benchmark_summary`**：汇总 Stage 1 所有经典 CNN 模型的 `metrics.json`，生成阶段性对比报告（准确率 vs 参数量 vs 延迟）。

---

## Stage 2：现代训练工程与 ViT / ConvNeXt 架构跃迁（Day 13 ~ Day 18）

- [ ] **Day 13 — `14_modern_training_tricks_cifar10`**：在 ResNet-18 上做现代训练配方消融实验（`torch.amp` 自动混合精度 + Label Smoothing + Mixup / CutMix），对比训练吞吐、显存与测试精度。
- [ ] **Day 14 — `15_convnext_micro_cifar10`**：参考 `facebookresearch/ConvNeXt` 从零实现适配 32x32 的 ConvNeXt-Micro（7x7 Depthwise Conv + LayerNorm + GELU + Inverted Bottleneck），对比经典 ResNet-18。
- [ ] **Day 15 — `16_vit_from_scratch_cifar10`**：参考 `lucidrains/vit-pytorch` 从零实现 Vision Transformer（Patch Embedding + Positional Encoding + Multi-Head Self-Attention），分析纯 ViT 在中小数据集上归纳偏置较弱的现象。
- [ ] **Day 16 — `17_hybrid_cnn_vit_cifar10`**：构建 Conv-Stem + Transformer Encoder 混合架构（Hybrid CNN-ViT），对比纯 ViT 在 CIFAR-10 上的收敛速度与准确率提升。
- [ ] **Day 17 — `18_cifar100_finegrained_resnet`**：将分类任务升级至 100 类细粒度 **CIFAR-100**（ResNet-34 + CosineAnnealing + Mixup），同时评测 Top-1 与 Top-5 准确率。
- [ ] **Day 18 — `19_knowledge_distillation_cifar10`**：实现知识蒸馏（Knowledge Distillation，KL 散度软标签 + 温度系数 T），用大模型 Teacher 蒸馏小模型 Student 并验证小模型精度增益。

---

## Stage 3：跳出分类——语义分割与目标检测（Day 19 ~ Day 24）

- [ ] **Day 19 — `20_unet_pet_segmentation`**：参考 `milesial/Pytorch-UNet` 从零手写 U-Net（Encoder-Decoder + Skip Connection），在 `torchvision.datasets.OxfordIIITPet` 宠物数据集上训练语义分割，计算 mIoU / Dice 并可视化原图、真值 Mask 与预测 Mask。
- [ ] **Day 20 — `21_segmentation_loss_ablation`**：在 Oxford-IIIT Pet 语义分割上对比 CrossEntropy、Dice Loss 与 CE+Dice 联合损失，分析前景/边界像素分割效果差异。
- [ ] **Day 21 — `22_fcn_vs_unet_segmentation`**：实现简化版 FCN（无细粒度跳跃连接）与 U-Net 同条件对比，定量与视觉双维度验证多尺度跳跃连接对边缘恢复的作用。
- [ ] **Day 22 — `23_detection_primitives_iou_nms`**：从零实现目标检测底层核心算法（Anchor 生成、IoU/GIoU 矩阵、NMS 非极大值抑制、PR 曲线与 AP/mAP 计算），附完整自测与可视化图。
- [ ] **Day 23 — `24_mini_object_detector_mnist`**：构建合成多数字定位+分类任务（Multi-MNIST），从零搭建轻量卷积检测头（分类 + 边框回归 SmoothL1 Loss），训练并可视化检测框与 mAP。
- [ ] **Day 24 — `25_faster_rcnn_finetune_demo`**：基于 `torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn` 在合成/轻量目标数据集上完成检测模型微调、NMS 推理可视化与速度/精度记录。

---

## Stage 4：自监督学习、生成模型与工程部署（Day 25 ~ Day 30）

- [ ] **Day 25 — `26_denoising_autoencoder_mnist`**：实现卷积去噪自编码器（Denoising Autoencoder），训练恢复加噪图像并绘制 PSNR/SSIM 与潜空间 t-SNE 分布图。
- [ ] **Day 26 — `27_vae_generative_mnist`**：参考 `AntixK/PyTorch-VAE` 从零手写变分自编码器（重参数化技巧 + 重构损失 + KL 散度），生成全新图像网格与潜空间二维流形插值可视化。
- [ ] **Day 27 — `28_mini_ddpm_diffusion_mnist`**：参考 `lucidrains/denoising-diffusion-pytorch` 从零实现轻量 Time-Conditioned U-Net 扩散模型（DDPM 前向加噪与反向迭代采样），可视化从纯噪声逐步生成清晰图像的去噪轨迹。
- [ ] **Day 28 — `29_simclr_self_supervised_cifar10`**：参考 `sthalles/SimCLR` 实现双视角数据增强与 NT-Xent 对比损失，无标签自监督预训练 ResNet 编码器并完成 Linear Probe 线性分类评测。
- [ ] **Day 29 — `30_model_compression_and_export`**：模型工程落地闭环——对训练好的 ResNet-18 执行非结构化剪枝、动态量化与 TorchScript 导出，横向对比 FP32 / FP16 / 剪枝 / 导出模型的体积、精度与吞吐量。
- [ ] **Day 30 — `31_capstone_cv_portfolio_report`**：全 4 阶段（Day 1 ~ Day 30）实验成果总汇编，自动生成跨任务全景对比图表与可直接用于科研汇报/简历展示的技术白皮书。
