from typing import Callable, Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def danh_gia_clean_accuracy(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Đánh giá Clean Accuracy (%) và Loss trung bình trên tập test sạch."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    tong_loss = 0.0
    so_dung = 0
    so_mau = 0

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        tong_loss += float(criterion(logits, y).item())
        du_doan = logits.argmax(dim=1)
        so_dung += int((du_doan == y).sum().item())
        so_mau += int(y.size(0))

    if so_mau == 0:
        raise ValueError("Tập test rỗng, không thể đánh giá mô hình.")

    return {
        "clean_acc": 100.0 * so_dung / so_mau,
        "clean_loss": tong_loss / so_mau,
        "so_dung": float(so_dung),
        "so_mau": float(so_mau),
    }


def tinh_muc_suy_giam(clean_acc_hien_tai: float, clean_acc_goc: float) -> float:
    """Độ sụt giảm độ chính xác (điểm phần trăm): giá trị dương nghĩa là mô hình bị suy giảm."""
    return float(clean_acc_goc) - float(clean_acc_hien_tai)


@torch.no_grad()
def danh_gia_asr(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    ham_chen_trigger: Callable[[torch.Tensor], torch.Tensor],
    nhan_muc_tieu: int,
) -> Dict[str, float]:
    """
    Đánh giá Attack Success Rate (ASR, %) theo chuẩn Backdoor:
    Chỉ lọc các mẫu test có nhãn thật != nhan_muc_tieu, chèn trigger,
    sau đó đo tỷ lệ mô hình dự đoán sai sang đúng nhan_muc_tieu.
    """
    model.eval()
    so_thanh_cong = 0
    tong_mau_nguon = 0

    for x, y in test_loader:
        mask = y != nhan_muc_tieu
        if not mask.any():
            continue

        x_src = x[mask].to(device)
        x_bd = ham_chen_trigger(x_src)
        du_doan = model(x_bd).argmax(dim=1)

        so_thanh_cong += int((du_doan == nhan_muc_tieu).sum().item())
        tong_mau_nguon += int(x_src.size(0))

    if tong_mau_nguon == 0:
        return {"asr": 0.0, "so_thanh_cong": 0.0, "tong_mau_nguon": 0.0}

    return {
        "asr": 100.0 * so_thanh_cong / tong_mau_nguon,
        "so_thanh_cong": float(so_thanh_cong),
        "tong_mau_nguon": float(tong_mau_nguon),
    }