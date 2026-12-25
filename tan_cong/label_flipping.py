import numpy as np
from torch.utils.data import Dataset, Subset


def lay_nhan_nhanh(dataset) -> np.ndarray:
    """Đọc mảng nhãn mà không kích hoạt transform ảnh (hỗ trợ cả Subset lồng nhau)."""
    if isinstance(dataset, Subset):
        nhan_cha = lay_nhan_nhanh(dataset.dataset)
        return nhan_cha[np.asarray(dataset.indices, dtype=np.int64)]
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if hasattr(targets, "detach"):
            return targets.detach().cpu().numpy()
        return np.asarray(targets)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))])


class TapDuLieuDaoNhan(Dataset):
    """Lớp bọc Dataset thực hiện đảo nhãn cục bộ cho client độc hại (không sửa dữ liệu gốc)."""

    def __init__(
        self,
        tap_goc: Dataset,
        che_do: str = "doi_xung",
        so_lop: int = 10,
        nhan_nguon: int = 0,
        nhan_dich: int = 1,
        ty_le_mau_doc: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.tap_goc = tap_goc
        self.che_do = che_do.strip().lower()
        self.so_lop = int(so_lop)
        self.nhan_nguon = int(nhan_nguon)
        self.nhan_dich = int(nhan_dich)
        self.ty_le_mau_doc = float(ty_le_mau_doc)

        if self.che_do not in {"doi_xung", "co_dinh", "ngau_nhien"}:
            raise ValueError(
                f"Chế độ đảo nhãn không hợp lệ: '{che_do}'. "
                "Chọn một trong: 'doi_xung', 'co_dinh', 'ngau_nhien'."
            )
        if not (0.0 <= self.ty_le_mau_doc <= 1.0):
            raise ValueError("ty_le_mau_doc phải nằm trong đoạn [0.0, 1.0].")
        if self.che_do == "co_dinh" and self.nhan_nguon == self.nhan_dich:
            raise ValueError("nhan_nguon và nhan_dich phải khác nhau ở chế độ 'co_dinh'.")

        rng = np.random.default_rng(seed)
        nhan_goc = lay_nhan_nhanh(tap_goc)
        so_mau = len(nhan_goc)

        if self.che_do == "co_dinh":
            ung_vien = np.where(nhan_goc == self.nhan_nguon)[0]
        else:
            ung_vien = np.arange(so_mau)

        so_bi_dao = int(round(len(ung_vien) * self.ty_le_mau_doc))
        if so_bi_dao > 0:
            vi_tri_chon = rng.choice(ung_vien, size=so_bi_dao, replace=False)
            self.vi_tri_dao = set(vi_tri_chon.tolist())
        else:
            self.vi_tri_dao = set()

        # Cố định ánh xạ nhãn ngẫu nhiên theo seed để nhãn không bị nhảy loạn giữa các epoch
        self._anh_xa_ngau_nhien = {}
        if self.che_do == "ngau_nhien":
            for idx in self.vi_tri_dao:
                y_int = int(nhan_goc[idx])
                cac_lop_khac = [c for c in range(self.so_lop) if c != y_int]
                self._anh_xa_ngau_nhien[idx] = int(rng.choice(cac_lop_khac))

    def __len__(self) -> int:
        return len(self.tap_goc)

    def __getitem__(self, idx: int):
        x, y = self.tap_goc[idx]
        y_int = int(y)
        if idx not in self.vi_tri_dao:
            return x, y_int

        if self.che_do == "doi_xung":
            return x, (self.so_lop - 1) - y_int
        if self.che_do == "co_dinh":
            return x, self.nhan_dich
        return x, self._anh_xa_ngau_nhien[idx]


class TanCongLabelFlipping:
    """
    Tấn công đầu độc dữ liệu bằng đảo nhãn (Data Poisoning):
    - 'doi_xung': y -> (so_lop - 1) - y (theo cấu hình SHARE).
    - 'co_dinh': chuyển riêng nhãn nhan_nguon -> nhan_dich.
    - 'ngau_nhien': đổi sang một nhãn sai ngẫu nhiên cố định theo seed.
    """

    ten: str = "label_flipping"

    def __init__(
        self,
        che_do: str = "doi_xung",
        so_lop: int = 10,
        nhan_nguon: int = 0,
        nhan_dich: int = 1,
        ty_le_mau_doc: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.che_do = che_do
        self.so_lop = int(so_lop)
        self.nhan_nguon = int(nhan_nguon)
        self.nhan_dich = int(nhan_dich)
        self.ty_le_mau_doc = float(ty_le_mau_doc)
        self.seed = int(seed)
        self._dem_luot = 0

    def dau_doc_du_lieu(self, tap_con: Dataset) -> Dataset:
        # Tạo seed riêng cho từng lượt client gọi để tránh trùng vị trí đảo giữa các client
        seed_luot = self.seed + self._dem_luot * 131
        self._dem_luot += 1
        return TapDuLieuDaoNhan(
            tap_goc=tap_con,
            che_do=self.che_do,
            so_lop=self.so_lop,
            nhan_nguon=self.nhan_nguon,
            nhan_dich=self.nhan_dich,
            ty_le_mau_doc=self.ty_le_mau_doc,
            seed=seed_luot,
        )