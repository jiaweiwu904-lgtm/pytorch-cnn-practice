import torch.nn as nn


def conv_block(in_c, out_c, use_bn=False):
    layers = [nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.ReLU(inplace=True))
    return layers


class FashionCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, use_bn=False, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            # 28x28 -> 14x14
            *conv_block(in_channels, 32, use_bn),
            *conv_block(32, 32, use_bn),
            nn.MaxPool2d(2, 2),
            # 14x14 -> 7x7
            *conv_block(32, 64, use_bn),
            *conv_block(64, 64, use_bn),
            nn.MaxPool2d(2, 2),
            # 7x7 -> 3x3
            *conv_block(64, 128, use_bn),
            nn.MaxPool2d(2, 2),
        )
        head = [
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(256, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_baseline_cnn(num_classes=10):
    return FashionCNN(in_channels=1, num_classes=num_classes, use_bn=False, dropout=0.0)


def build_modern_cnn(num_classes=10, dropout=0.4):
    return FashionCNN(in_channels=1, num_classes=num_classes, use_bn=True, dropout=dropout)
