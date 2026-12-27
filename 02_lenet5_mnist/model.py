"""Classic LeNet-5 Convolutional Neural Network for 28x28 grayscale datasets.

References:
- LeCun et al., "Gradient-Based Learning Applied to Document Recognition" (1998)
- WZMIAOMIAO/deep-learning-for-image-processing (pytorch_classification/Test1_official_demo)
- bentrevett/pytorch-image-classification (2_lenet.ipynb)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LeNet5(nn.Module):
    """LeNet-5 adapted cleanly for 28x28 inputs via padding=2 in Conv1.

    Feature maps (for input 1x28x28):
      Conv1 (1 -> 6, k=5, pad=2)  : (N, 6, 28, 28)
      Pool1 (k=2, s=2)            : (N, 6, 14, 14)
      Conv2 (6 -> 16, k=5, pad=0) : (N, 16, 10, 10)
      Pool2 (k=2, s=2)            : (N, 16, 5, 5) -> Flatten -> 400
      FC1   (400 -> 120)          : (N, 120)
      FC2   (120 -> 84)           : (N, 84)
      FC3   (84 -> num_classes)   : (N, 10)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        modern: bool = True,
    ) -> None:
        super().__init__()
        act_layer = nn.ReLU if modern else nn.Tanh
        pool_layer = nn.MaxPool2d if modern else nn.AvgPool2d

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5, stride=1, padding=2),
            act_layer(),
            pool_layer(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            act_layer(),
            pool_layer(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            act_layer(),
            nn.Linear(120, 84),
            act_layer(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x
