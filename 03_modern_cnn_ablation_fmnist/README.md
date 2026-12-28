# 03 — Modern CNN 消融实验（Fashion-MNIST）

## 1. 实验目的
前一天 LeNet-5 在 Fashion-MNIST 上测试准确率停在 90.79%，训练集和测试集已经拉开差距。这次用同样的 3 阶段卷积骨架跑一组对照实验，看 BatchNorm、Dropout、Weight Decay 和基础数据增强对收敛和过拟合的实际影响。

## 2. 对照设计
两组模型共享同一套 3×3 卷积骨架（32 → 64 → 128 通道 + 256 维全连接头），优化器统一为 Adam（lr=1e-3, CosineAnnealingLR, batch_size=128, seed=42）：

| 组别 | BatchNorm | Dropout | Weight Decay | 数据增强 |
|---|---|---|---|---|
| Baseline SimpleCNN | 无 | 0.0 | 0 | 无 |
| ModernCNN | 每层卷积后加 BN | 0.4 | 1e-4 | `RandomCrop(28, pad=4)` + `RandomHorizontalFlip` |

网络结构：
```text
Input (1x28x28)
  -> [Conv3x3(32) x2] -> MaxPool(2)   # 14x14
  -> [Conv3x3(64) x2] -> MaxPool(2)   # 7x7
  -> [Conv3x3(128)]   -> MaxPool(2)   # 3x3
  -> Flatten (1152) -> Linear(256) -> [Dropout] -> Linear(10)
```

加 BN 后卷积层去掉了 `bias`（省掉 320 个偏置参数），但 BN 引入了 640 个可学习仿射参数（`weight` + `bias`），所以 ModernCNN 总参数量比 Baseline 多 320。

## 3. 实验结果

> 硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU (CUDA 13.0)，PyTorch `2.14.1+cu130`。

| 模型 | 参数量 | 训练轮数 | 最佳测试准确率 | 最终训练准确率 | 最终测试准确率 | 泛化差距 (Train-Test) | 最终 Test Loss | 训练耗时 | 单图推理延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline SimpleCNN | 436,586 | 20 | 92.89% (Epoch 20) | 100.00% | 92.89% | 7.11% | 0.5467 | 501.8s | 1.368 ms |
| ModernCNN (BN+Drop+Aug) | 436,906 | 20 | **93.69%** (Epoch 19) | 94.31% | 93.68% | **0.63%** | **0.1805** | 715.9s | 1.779 ms |

### 消融对比曲线
![Ablation Comparison](results/ablation_comparison.png)

### ModernCNN 训练曲线与预测样例
![ModernCNN Training Curves](results/modern_training_curves.png)
![ModernCNN Predictions](results/modern_sample_predictions.png)

（前 16 张测试样例全部预测正确，其中 Shirt 那张置信度 71%，其余都在 99%~100%。）

## 4. 观察与取舍
- **过拟合控制**：Baseline 在 Epoch 6 时 test loss 就触底（0.2250），之后一路涨到 Epoch 20 的 0.5467，训练准确率在 Epoch 18 已经背到 100.00%，Train-Test 差距拉到 7.11%；ModernCNN 的 test loss 持续降到 Epoch 20 的 0.1805，差距压到了 0.63%。
- **精度与前中期速度**：前 7 个 epoch 反而是 Baseline 涨得更快（因为没有随机裁剪/翻转和 Dropout 干扰），到 Epoch 10~11 左右 ModernCNN 才反超。相比 Day 1 的 LeNet-5（61.7K 参数，90.79%），单纯加宽到这套 3×3 骨架就提升了 +2.10%（到 92.89%），加上 BN + Dropout + WD + Aug 再多 +0.80%（到 93.69%，总计 +2.90%）。
- **开销代价**：ModernCNN 训练多花了约 43% 时间（715.9s vs 501.8s），主要是 Windows 下 `num_workers=0` 时 CPU 逐批做数据增强比较慢，加上 BN 的额外开销；batch=1 单图推理也从 1.368 ms 升到 1.779 ms。另外这组实验把 BN、Dropout、Weight Decay 和数据增强绑在一起改了，没法单独拆分各自贡献多少，后面如果想细究需要再做单项对照。

## 5. 运行方式
```bash
# 完整对照实验（依次跑 baseline 和 modern）
python 03_modern_cnn_ablation_fmnist/train.py --epochs 20

# 只跑单组
python 03_modern_cnn_ablation_fmnist/train.py --variant modern --epochs 20
```
