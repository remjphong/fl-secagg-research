import os
from typing import Tuple
from torchvision import datasets, transforms


def tai_du_lieu(ten_du_lieu: str, thu_muc: str = "./du_lieu/raw") -> Tuple[datasets.VisionDataset, datasets.VisionDataset]:
    """
    Tải bộ dữ liệu huấn luyện (train) và kiểm thử (test) thật từ torchvision.
    Hỗ trợ: 'mnist', 'cifar10'.
    """
    os.makedirs(thu_muc, exist_ok=True)
    ten = ten_du_lieu.strip().lower()

    if ten == "mnist":
        # Mean và Std chuẩn của tập MNIST (60.000 ảnh train)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        tap_train = datasets.MNIST(root=thu_muc, train=True, download=True, transform=transform)
        tap_test = datasets.MNIST(root=thu_muc, train=False, download=True, transform=transform)
        return tap_train, tap_test

    if ten == "cifar10":
        # Mean và Std chuẩn của tập CIFAR-10 (50.000 ảnh train)
        mean_cifar = (0.4914, 0.4822, 0.4465)
        std_cifar = (0.2023, 0.1994, 0.2010)

        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean_cifar, std_cifar),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean_cifar, std_cifar),
        ])
        tap_train = datasets.CIFAR10(root=thu_muc, train=True, download=True, transform=transform_train)
        tap_test = datasets.CIFAR10(root=thu_muc, train=False, download=True, transform=transform_test)
        return tap_train, tap_test

    raise ValueError(f"Chưa hỗ trợ bộ dữ liệu '{ten_du_lieu}'. Chỉ hỗ trợ: 'mnist', 'cifar10'.")