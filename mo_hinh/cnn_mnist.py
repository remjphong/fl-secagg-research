import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNMnist(nn.Module):
    """
    Mạng CNN chuẩn cho MNIST (theo McMahan et al., 2017 - FedAvg):
    Conv(1->32, 5x5) -> Pool -> Conv(32->64, 5x5) -> Pool -> FC(1024->512) -> FC(512->10)
    """

    def __init__(self, so_lop: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, so_lop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))   # (B, 32, 12, 12)
        x = self.pool(F.relu(self.conv2(x)))   # (B, 64, 4, 4)
        x = torch.flatten(x, 1)                # (B, 1024)
        x = F.relu(self.fc1(x))                # (B, 512)
        return self.fc2(x)                     # (B, so_lop)