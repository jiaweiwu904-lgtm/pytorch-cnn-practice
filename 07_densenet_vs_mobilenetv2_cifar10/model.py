import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBottleneck(nn.Module):
    def __init__(self, in_planes, growth_rate):
        super().__init__()
        mid = 4 * growth_rate
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, mid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return torch.cat([out, x], dim=1)


class Transition(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_planes)
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)

    def forward(self, x):
        out = self.conv(F.relu(self.bn(x), inplace=True))
        return F.avg_pool2d(out, 2)


class DenseNetCIFAR(nn.Module):
    # Compact DenseNet-121 layout with growth_rate=12 (~1.0M params)
    def __init__(self, block_config=(6, 12, 24, 16), growth_rate=12, reduction=0.5, num_classes=10):
        super().__init__()
        self.growth_rate = growth_rate
        num_planes = 2 * growth_rate
        self.conv1 = nn.Conv2d(3, num_planes, kernel_size=3, padding=1, bias=False)

        stages = []
        for idx, n_layers in enumerate(block_config):
            stages.append(self._make_dense_block(num_planes, n_layers))
            num_planes += n_layers * growth_rate
            if idx != len(block_config) - 1:
                out_planes = int(math.floor(num_planes * reduction))
                stages.append(Transition(num_planes, out_planes))
                num_planes = out_planes

        self.features = nn.Sequential(*stages)
        self.bn = nn.BatchNorm2d(num_planes)
        self.fc = nn.Linear(num_planes, num_classes)

    def _make_dense_block(self, in_planes, n_layers):
        layers = []
        for _ in range(n_layers):
            layers.append(DenseBottleneck(in_planes, self.growth_rate))
            in_planes += self.growth_rate
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.features(out)
        out = F.relu(self.bn(out), inplace=True)
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        return self.fc(out)


class InvertedResidual(nn.Module):
    def __init__(self, in_planes, out_planes, expansion, stride):
        super().__init__()
        self.use_res = (stride == 1 and in_planes == out_planes)
        mid = in_planes * expansion

        layers = []
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_planes, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            ])
        # Depthwise 3x3 + pointwise linear bottleneck (no ReLU after projection)
        layers.extend([
            nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid, out_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_planes),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class MobileNetV2CIFAR(nn.Module):
    # (expansion, out_channels, num_blocks, stride) tuned for 32x32 input
    cfg = [
        (1, 16, 1, 1),
        (6, 24, 2, 1),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]

    def __init__(self, num_classes=10, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        layers = []
        in_planes = 32
        for exp, out_c, n_blocks, stride in self.cfg:
            strides = [stride] + [1] * (n_blocks - 1)
            for s in strides:
                layers.append(InvertedResidual(in_planes, out_c, exp, s))
                in_planes = out_c
        self.layers = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Conv2d(320, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        out = self.stem(x)
        out = self.layers(out)
        out = self.head(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = torch.flatten(out, 1)
        return self.fc(self.dropout(out))


def build_model(name, num_classes=10):
    if name == "densenet":
        return DenseNetCIFAR(num_classes=num_classes)
    if name == "mobilenetv2":
        return MobileNetV2CIFAR(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")
