import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlockCifar(nn.Module):
    """Khối Residual cơ bản (2 lớp Conv 3x3) cho ResNet CIFAR."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNetCifar(nn.Module):
    """
    Kiến trúc ResNet chuẩn cho CIFAR-10 (He et al., 2016):
    Tổng số lớp = 6*n + 2. Với n=3 -> ResNet-20 (~0.27M tham số).
    """

    def __init__(self, so_block_moi_tang: int = 3, so_lop: int = 10):
        super().__init__()
        self.in_channels = 16

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._tao_tang(16, so_block_moi_tang, stride=1)
        self.layer2 = self._tao_tang(32, so_block_moi_tang, stride=2)
        self.layer3 = self._tao_tang(64, so_block_moi_tang, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, so_lop)

        self._khoi_tao_trong_so()

    def _tao_tang(self, out_channels: int, so_block: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (so_block - 1)
        cac_lop = []
        for s in strides:
            cac_lop.append(BasicBlockCifar(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels
        return nn.Sequential(*cac_lop)

    def _khoi_tao_trong_so(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def tao_resnet20(so_lop: int = 10) -> ResNetCifar:
    return ResNetCifar(so_block_moi_tang=3, so_lop=so_lop)