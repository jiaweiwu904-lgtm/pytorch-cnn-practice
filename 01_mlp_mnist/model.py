"""Multilayer Perceptron (MLP) for MNIST handwritten digit classification.

Inspired by:
- yunjey/pytorch-tutorial (01-basics/feedforward_neural_network)
- bentrevett/pytorch-image-classification (1_mlp.ipynb)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MNISTMLP(nn.Module):
    """3-layer fully connected neural network with BatchNorm and Dropout.

    Input shape : (N, 1, 28, 28) -> flattened to (N, 784)
    Hidden 1    : 784 -> 512 + BatchNorm1d + ReLU + Dropout
    Hidden 2    : 512 -> 256 + BatchNorm1d + ReLU + Dropout
    Output      : 256 -> 10 logits
    """

    def __init__(
        self,
        input_dim: int = 28 * 28,
        hidden_dims: tuple[int, int] = (512, 256),
        num_classes: int = 10,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
