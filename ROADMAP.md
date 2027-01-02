# PyTorch 深度学习与计算机视觉 20 天进阶实战路线图（2026-12-27 ~ 2027-01-15）

本路线图采用 **4 阶段 20 天紧凑对照实验设计**（经典 CNN 分类 → 现代训练工程与 ViT/ConvNeXt → 语义分割与目标检测 → 自监督/生成模型/工程部署）。通过复用统一训练模板 `common/utils.py`，并将关联架构合并为**对照/消融实验**，在 20 天内高质量完成全部核心模块（每天 1 个完整可复现实验：模型实现 + RTX 5060 实跑训练 + 曲线与结果可视化 + 中文实验报告 + GitHub 提交）。

---

## 精选 GitHub 参考项目库

### Stage 1：经典神经网络与 CNN 基石
- [yunjey/pytorch-tutorial](https://github.com/yunjey/pytorch-tutorial) — PyTorch 极简入门教程（MLP / CNN / ResNet）
- [bentrevett/pytorch-image-classification](https://github.com/bentrevett/pytorch-image-classification) — MLP → LeNet → AlexNet → VGG → ResNet 循序渐进实战
- [WZMIAOMIAO/deep-learning-for-image-processing](https://github.com/WZMIAOMIAO/deep-learning-for-image-processing) — 经典 CV 骨干网络与检测/分割 PyTorch 逐行复现
- [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) — CIFAR-10 经典视觉模型高精度基准集合

### Stage 2：现代训练技巧与 ViT / ConvNeXt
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

## Stage 1：经典神经网络与 CNN 分类基石（Day 1 ~ Day 8 · 12/27 ~ 01/03）

- [x] **Day 1 (2026-12-27) — `01_mlp_mnist` & `02_lenet5_mnist`**：实现 3 层 MLP (MNIST: 98.58%, 537K params) 与经典 LeNet-5 CNN (MNIST: 99.16%, Fashion-MNIST: 90.79%, 61.7K params)，对比全连接网络与卷积网络的参数量及准确率差异。
- [x] **Day 2 (2026-12-28) — `03_modern_cnn_ablation_fmnist`**：在 Fashion-MNIST 上用同一套 3×3 卷积骨架做 Baseline vs ModernCNN (BN + Dropout + WD + Aug) 对照实验。Baseline 最佳 **92.89%**（Train 100.00%，test loss 反弹到 0.5467，gap 7.11%）；ModernCNN 最佳 **93.69%**（test loss 持续降到 0.1805，gap 压到 0.63%）。
- [x] **Day 3 (2026-12-29) — `04_alexnet_vs_vgg11_cifar10`**：适配 CIFAR-10 实现 AlexNet 与 VGG-11 (BN) 同台对比（24 epochs, SGD+Cosine, AMP）。AlexNet 最佳 **84.64%**（7.18M 参数，65.8% 在 FC 头，1.503 ms）；VGG-11 (BN) 最佳 **89.23%**（9.23M 参数，99.9% 在卷积层，2.194 ms），高出 +4.59%。
- [x] **Day 4 (2026-12-30) — `05_googlenet_cifar10`**：从零实现适配 CIFAR-10 的 GoogLeNet（9 个带 BN 的 Inception 块 + 3×3 stem，25 epochs, lr=0.05, SGD+Cosine, AMP）。最佳测试准确率 **93.41%**（Epoch 23，test loss 0.2339），5.87M 参数（比 VGG-11 BN 少 36.4%），但多分支开销使耗时达 2496.4s、单图延迟 6.803 ms。
- [x] **Day 5 (2027-01-01) — `06_resnet18_senet_cifar10`**：从零实现适配 CIFAR-10 的 ResNet-18 与 SE-ResNet-18 消融对比（25 epochs, lr=0.1, SGD+Cosine, AMP）。ResNet-18 最佳 **92.48%**（Epoch 25，11.17M 参数，870.1s，1.799 ms）；SE-ResNet-18 最佳 **93.06%**（Epoch 24，11.26M 参数，+0.58%，941.3s，但 batch=1 延迟升至 3.401 ms）。
- [x] **Day 6 (2027-01-02) — `07_densenet_vs_mobilenetv2_cifar10`**：从零实现适配 CIFAR-10 的轻量 DenseNet (`k=12`) 与 MobileNetV2 同台对比（25 epochs, lr=0.05, SGD+Cosine, AMP）。DenseNet 仅 1.00M 参数达到 **92.18%**（Epoch 24，1605.7s），但层深与频繁 `cat` 导致 b=1 延迟 16.023 ms（b=64 为 18.183 ms）；MobileNetV2 2.24M 参数达到 **91.46%**（Epoch 25，1001.6s，b=1 4.079 ms / b=64 11.287 ms）。
- [x] **Day 7 (2027-01-02) — `08_gradcam_and_confusion_analysis`**：复用 Day 5 训练好的 ResNet-18 权重（92.48% Acc，1.596 ms），实现 Grad-CAM 类激活热力图（`layer4[-1]`）与 10×10 归一化混淆矩阵分析。最高类别 `automobile` **97.1%**，最低 `cat` **82.7%**；`cat <-> dog` 双向误分 145 张（`cat->dog` 77，`dog->cat` 68），占全部 752 个错误的 19.3%。
- [ ] **Day 8 (2027-01-03) — `09_transfer_learning_and_stage1_summary`**：使用 `torchvision` 预训练 ResNet-18 完成迁移学习（冻结特征层 vs 全量微调对比），并输出 Stage 1 全模型阶段对比汇总报告。

---

## Stage 2：现代训练技巧与 ViT / ConvNeXt（Day 9 ~ Day 12 · 01/04 ~ 01/07）

- [ ] **Day 9 (2027-01-04) — `10_modern_training_tricks_cifar10`**：在 ResNet-18 上做现代训练配方消融实验（`torch.amp` 自动混合精度 + Label Smoothing + Mixup / CutMix），对比训练速度、显存与测试精度。
- [ ] **Day 10 (2027-01-05) — `11_convnext_micro_cifar10`**：参考 `facebookresearch/ConvNeXt` 从零实现适配 32×32 的 ConvNeXt-Micro（7×7 Depthwise Conv + LayerNorm + GELU + Inverted Bottleneck），对比经典 ResNet-18。
- [ ] **Day 11 (2027-01-06) — `12_vit_vs_hybrid_cnn_vit_cifar10`**：参考 `lucidrains/vit-pytorch` 从零实现纯 Vision Transformer (ViT) 与 Conv-Stem 混合架构 (Hybrid CNN-ViT) 同台对比，验证局部归纳偏置在中小数据集上的关键作用。
- [ ] **Day 12 (2027-01-07) — `13_cifar100_and_distillation`**：将分类任务升级至 100 类细粒度 **CIFAR-100**（评测 Top-1 / Top-5 准确率），并在 CIFAR-10 上完成知识蒸馏（Teacher → Student，KL 散度软标签）实战。

---

## Stage 3：跳出分类——语义分割与目标检测（Day 13 ~ Day 16 · 01/08 ~ 01/11）

- [ ] **Day 13 (2027-01-08) — `14_unet_pet_segmentation`**：参考 `milesial/Pytorch-UNet` 从零手写 U-Net（Encoder-Decoder + Skip Connection），在 `torchvision.datasets.OxfordIIITPet` 上训练宠物语义分割，计算 mIoU / Dice 并可视化原图、真值 Mask 与预测 Mask。
- [ ] **Day 14 (2027-01-09) — `15_fcn_vs_unet_loss_ablation`**：在 Oxford-IIIT Pet 语义分割上完成 FCN vs U-Net 架构对比及 CrossEntropy vs Dice vs CE+Dice 联合损失消融实验，分析边缘精细恢复差异。
- [ ] **Day 15 (2027-01-10) — `16_detection_primitives_and_mini_detector`**：从零实现目标检测核心底座（Anchor、IoU/GIoU、NMS、AP/mAP），并在合成 Multi-MNIST 多目标定位数据上训练轻量单阶段检测头（分类 + SmoothL1 边框回归）与检测框可视化。
- [ ] **Day 16 (2027-01-11) — `17_faster_rcnn_finetune_demo`**：基于 `torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn` 完成两阶段目标检测迁移微调、检测框可视化与速度/精度评测。

---

## Stage 4：自监督学习、生成模型与工程部署收官（Day 17 ~ Day 20 · 01/12 ~ 01/15）

- [ ] **Day 17 (2027-01-12) — `18_dae_vs_vae_mnist`**：实现卷积去噪自编码器（DAE）与变分自编码器（VAE，参考 `AntixK/PyTorch-VAE`），完成图像去噪、潜空间 t-SNE 可视化以及 VAE 全新数字生成与二维流形插值。
- [ ] **Day 18 (2027-01-13) — `19_mini_ddpm_diffusion_mnist`**：参考 `lucidrains/denoising-diffusion-pytorch` 从零实现轻量 Time-Conditioned U-Net 扩散模型（DDPM 前向加噪 + 反向迭代采样），可视化从纯噪声逐步生成清晰图像的去噪轨迹。
- [ ] **Day 19 (2027-01-14) — `20_simclr_and_model_export`**：参考 `sthalles/SimCLR` 实现无标签对比预训练与 Linear Probe 评测，并完成 ResNet-18 的非结构化剪枝、动态量化与 TorchScript 导出（对比体积、精度与吞吐量）。
- [ ] **Day 20 (2027-01-15) — `21_capstone_20day_portfolio_report`**：汇总 20 天 4 个阶段的实验结果，自动生成跨任务对比图和整理好的实验总结报告。
