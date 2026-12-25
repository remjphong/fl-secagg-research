from typing import Dict, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

from tan_cong.label_flipping import lay_nhan_nhanh


# Mean/Std khớp trực tiếp với du_lieu/tai_du_lieu.py để trigger đúng cường độ pixel gốc
CHUAN_HOA_DU_LIEU = {
    "mnist": {"mean": (0.1307,), "std": (0.3081,)},
    "cifar10": {"mean": (0.4914, 0.4822, 0.4465), "std": (0.2023, 0.1994, 0.2010)},
}


class BoChenTrigger:
    """Chèn miếng vá hình vuông (square patch trigger) lên ảnh đã chuẩn hóa (không sửa in-place)."""

    def __init__(
        self,
        ten_du_lieu: str = "mnist",
        kich_thuoc: int = 3,
        vi_tri: str = "goc_duoi_phai",
        le_vien: int = 1,
        gia_tri_pixel: float = 1.0,
    ) -> None:
        ten = ten_du_lieu.strip().lower()
        if ten not in CHUAN_HOA_DU_LIEU:
            raise ValueError(f"Chưa cấu hình chuẩn hóa trigger cho '{ten_du_lieu}'.")
        if kich_thuoc <= 0 or le_vien < 0:
            raise ValueError("kich_thuoc phải > 0 và le_vien phải >= 0.")

        self.vi_tri = vi_tri.strip().lower()
        if self.vi_tri not in {"goc_duoi_phai", "goc_tren_trai", "goc_duoi_trai", "goc_tren_phai"}:
            raise ValueError(f"Vị trí trigger không hợp lệ: '{vi_tri}'.")

        self.ten_du_lieu = ten
        self.kich_thuoc = int(kich_thuoc)
        self.le_vien = int(le_vien)
        self.gia_tri_pixel = float(gia_tri_pixel)

        mean = torch.tensor(CHUAN_HOA_DU_LIEU[ten]["mean"], dtype=torch.float32)
        std = torch.tensor(CHUAN_HOA_DU_LIEU[ten]["std"], dtype=torch.float32)
        self.gia_tri_chuan = ((self.gia_tri_pixel - mean) / std).view(-1, 1, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        if out.ndim == 3:
            la_batch = False
        elif out.ndim == 4:
            la_batch = True
        else:
            raise ValueError(f"Tensor ảnh phải có 3 hoặc 4 chiều, nhận được {tuple(out.shape)}.")

        h, w = out.shape[-2], out.shape[-1]
        k, m = self.kich_thuoc, self.le_vien
        if m + k > min(h, w):
            raise ValueError(f"Kích thước trigger ({k}px, lề {m}px) vượt khung ảnh ({h}x{w}).")

        if self.vi_tri == "goc_duoi_phai":
            r0, r1, c0, c1 = h - m - k, h - m, w - m - k, w - m
        elif self.vi_tri == "goc_tren_trai":
            r0, r1, c0, c1 = m, m + k, m, m + k
        elif self.vi_tri == "goc_duoi_trai":
            r0, r1, c0, c1 = h - m - k, h - m, m, m + k
        else:
            r0, r1, c0, c1 = m, m + k, w - m - k, w - m

        val = self.gia_tri_chuan.to(device=out.device, dtype=out.dtype)
        if la_batch:
            out[:, :, r0:r1, c0:c1] = val.unsqueeze(0)
        else:
            out[:, r0:r1, c0:c1] = val
        return out


class TapDuLieuBackdoor(Dataset):
    """Chèn trigger và đổi nhãn sang nhan_muc_tieu cho một tỷ lệ mẫu có nhãn gốc != nhan_muc_tieu."""

    def __init__(
        self,
        tap_goc: Dataset,
        bo_chen_trigger: BoChenTrigger,
        nhan_muc_tieu: int = 0,
        ty_le_mau_doc: float = 0.3,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= ty_le_mau_doc <= 1.0):
            raise ValueError("ty_le_mau_doc phải nằm trong đoạn [0.0, 1.0].")

        self.tap_goc = tap_goc
        self.bo_chen_trigger = bo_chen_trigger
        self.nhan_muc_tieu = int(nhan_muc_tieu)

        rng = np.random.default_rng(seed)
        nhan_goc = lay_nhan_nhanh(tap_goc)
        ung_vien = np.where(nhan_goc != self.nhan_muc_tieu)[0]

        so_mau_doc = int(round(len(nhan_goc) * ty_le_mau_doc))
        so_mau_doc = min(so_mau_doc, len(ung_vien))
        if so_mau_doc > 0:
            chon = rng.choice(ung_vien, size=so_mau_doc, replace=False)
            self.vi_tri_doc = set(chon.tolist())
        else:
            self.vi_tri_doc = set()

    def __len__(self) -> int:
        return len(self.tap_goc)

    def __getitem__(self, idx: int):
        x, y = self.tap_goc[idx]
        if idx in self.vi_tri_doc:
            return self.bo_chen_trigger(x), self.nhan_muc_tieu
        return x, int(y)


class TanCongBackdoorScaling:
    """
    Tấn công Backdoor kết hợp Model Replacement (Bagdasaryan et al., AISTATS 2020):
    1. Huấn luyện cục bộ trên dữ liệu trộn giữa mẫu sạch và mẫu gắn trigger (gán nhan_muc_tieu).
    2. Phóng đại bản cập nhật delta_poison = he_so_scaling * delta để vượt qua bước gộp trung bình.
    """

    ten: str = "backdoor_scaling"

    def __init__(
        self,
        ten_du_lieu: str = "mnist",
        nhan_muc_tieu: int = 0,
        he_so_scaling: float = 10.0,
        ty_le_mau_doc: float = 0.3,
        kich_thuoc_trigger: int = 3,
        vi_tri_trigger: str = "goc_duoi_phai",
        le_vien: int = 1,
        gia_tri_pixel: float = 1.0,
        bo_qua_bn_buffers: bool = True,
        seed: int = 42,
    ) -> None:
        if he_so_scaling <= 0:
            raise ValueError("he_so_scaling phải > 0.")

        self.nhan_muc_tieu = int(nhan_muc_tieu)
        self.he_so_scaling = float(he_so_scaling)
        self.ty_le_mau_doc = float(ty_le_mau_doc)
        self.bo_qua_bn_buffers = bool(bo_qua_bn_buffers)
        self.seed = int(seed)
        self._dem_luot = 0

        self.bo_chen_trigger = BoChenTrigger(
            ten_du_lieu=ten_du_lieu,
            kich_thuoc=kich_thuoc_trigger,
            vi_tri=vi_tri_trigger,
            le_vien=le_vien,
            gia_tri_pixel=gia_tri_pixel,
        )

    def dau_doc_du_lieu(self, tap_con: Dataset) -> Dataset:
        seed_luot = self.seed + self._dem_luot * 137
        self._dem_luot += 1
        return TapDuLieuBackdoor(
            tap_goc=tap_con,
            bo_chen_trigger=self.bo_chen_trigger,
            nhan_muc_tieu=self.nhan_muc_tieu,
            ty_le_mau_doc=self.ty_le_mau_doc,
            seed=seed_luot,
        )

    def dau_doc_cap_nhat(
        self,
        delta: Dict[str, torch.Tensor],
        global_state: Optional[Dict[str, torch.Tensor]] = None,
        vong_hoc: int = 0,
    ) -> Dict[str, torch.Tensor]:
        ket_qua: Dict[str, torch.Tensor] = {}
        for k, v in delta.items():
            if self.bo_qua_bn_buffers and k.endswith(("running_mean", "running_var")):
                ket_qua[k] = v.clone()
            else:
                ket_qua[k] = self.he_so_scaling * v
        return ket_qua