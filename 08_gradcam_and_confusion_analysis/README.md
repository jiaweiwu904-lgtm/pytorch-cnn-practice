# 08 — Grad-CAM 可视化与混淆矩阵分析（CIFAR-10）

## 1. 实验目的
前几天都在盯准确率曲线，这次把之前训好的 ResNet-18 拿出来看看错在哪里、模型判断时主要看图像的哪个区域：
1. 统计 CIFAR-10 十个类别的准确率与 10×10 归一化混淆矩阵，找出最容易混淆的类别对
2. 手写 Grad-CAM（Forward / Backward Hook），把最后一层 `layer4[-1]` 的梯度加权热力图叠到原图上，对照看看分对和分错的样本

## 2. Grad-CAM 实现要点
对目标类别得分 $y^c$ 关于最后一层特征图 $A^k$ 求偏导，空间全局平均得到通道权重：
$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$
将热力图双线性插值回 `32×32` 并做 min-max 归一化后，按 `alpha=0.45` 叠加在反归一化的 RGB 原图上。

权重加载逻辑：默认直接复用 `06_resnet18_senet_cifar10/checkpoints/resnet18_best.pth`；如果本地不存在该权重文件，脚本会自动训练一份 ResNet-18 再进行分析。

## 3. 分析结果

直接加载 `06_resnet18_senet_cifar10/checkpoints/resnet18_best.pth` 在 RTX 5060 Laptop GPU（PyTorch `2.14.1+cu130`）上评测 CIFAR-10 测试集（10,000 张）：

- 整体测试集准确率：**92.48%**（与 Day 5 训练记录一致，共分错 752 张；单图推理延迟 `1.5964 ms`）
- 最高准确率类别：`automobile` **97.1%**（其次是 `ship` 95.3%、`truck` 95.1%、`horse` 95.0%、`frog` 94.4%）
- 最低准确率类别：`cat` **82.7%**（其次是 `dog` 89.2%、`bird` 89.8%），最高与最低类别相差 14.4 个百分点
- Top-5 易混淆类别对（真值 → 预测）：
  1. `cat -> dog`：77 张（7.7%）
  2. `dog -> cat`：68 张（6.8%）
  3. `truck -> automobile`：31 张（3.1%）
  4. `cat -> deer`：26 张（2.6%）
  5. `bird -> deer`：23 张（2.3%）

仅 `cat <-> dog` 双向互混就有 145 张，占全部 752 个错误样本的 19.3%。

### 各类别准确率

| 类别 | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Acc (%) | 93.2 | 97.1 | 89.8 | 82.7 | 93.0 | 89.2 | 94.4 | 95.0 | 95.3 | 95.1 |

### 10×10 归一化混淆矩阵
![Confusion Matrix](results/confusion_matrix.png)

### Grad-CAM 热力图样例（原图 vs 激活叠加）
![Grad-CAM Grid](results/gradcam_grid.png)

## 4. 观察记录
- **正确预测样本**：6 张分对的图里（`cat`、`ship`、`airplane`、`frog`、`automobile`、`truck`，置信度 99%~100%），红色高亮区基本都落在物体主体上。比较明显的是 `airplane` 避开了顶部红色文字，`frog` 压住了周围绿草背景，`ship` 也只关注船体中部而不是上方浅色天空；`automobile` 稍微有一点溢出到左侧红色背景。
- **误分类样本**：
  - `deer -> ship (67%)`：小图里的鹿本身像素很糊，前景有一条偏浅的水平亮带，热力图其实落在了主体位置，但模型置信度不高，可能把模糊的水平轮廓误看成了水面船体。
  - `automobile -> truck (89%)`：一张灰度老式汽车，上半部分车厢方正、偏高，热力图重点打在左侧高耸的方正车身结构上，直接高置信度判成了 `truck`。
- **分辨率局限**：CIFAR-10 原图只有 `32×32`，ResNet-18 的 `layer4[-1]` 特征图尺寸只有 `4×4`，再双线性插值回 `32×32` 后热力图必然偏糊、呈块状，只能看个大概关注区域，很难贴合细轮廓；如果要看更细的定位，可以往更浅的 `layer3` 挂 Hook 对比。

## 5. 运行方式
```bash
# 默认加载 06_resnet18_senet_cifar10 的最佳权重并生成分析图
python 08_gradcam_and_confusion_analysis/train.py

# 不复用外部权重，本地重新训练后分析
python 08_gradcam_and_confusion_analysis/train.py --force-train --epochs 30
```
