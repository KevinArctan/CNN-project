import torch.nn as nn


NUM_CLASSES = 43


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 双卷积块：在下采样前先充分提取局部特征
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_channels),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    """改进版纯 CNN，用于 GTSRB 43 类交通标志分类。"""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 特征提取部分：通道数逐层增加，空间尺寸逐层减小
        self.features = nn.Sequential(
            ConvBlock(3, 32),      # 32x32 -> 16x16
            ConvBlock(32, 64),     # 16x16 -> 8x8
            ConvBlock(64, 128),    # 8x8 -> 4x4
            ConvBlock(128, 256),   # 4x4 -> 2x2
        )
        # 自适应平均池化将空间特征压缩为固定长度向量
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # 分类头：全连接层输出 43 个类别
        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)
