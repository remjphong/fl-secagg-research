import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from loi_he_thong.secagg import (
    GiaoThucSecAgg,
    lam_phang_delta,
    phuc_hoi_delta,
    tong_hop_khong_ma_hoa,
)


def chia_cum_ngau_nhien(
    client_ids: List[int],
    kich_thuoc_cum: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """
    Chia ngẫu nhiên client_ids thành các cụm tách rời có kích thước >= 2
    để đảm bảo mỗi cụm đều bảo toàn được tính che giấu cá nhân của SecAgg.
    """
    n = len(client_ids)
    m = max(2, int(kich_thuoc_cum))
    if n < 2 * m:
        if n >= 4:
            perm = rng.permutation(client_ids).tolist()
            mid = n // 2
            return [perm[:mid], perm[mid:]]
        return [list(client_ids)]

    perm = rng.permutation(client_ids).tolist()
    cac_cum = [perm[i : i + m] for i in range(0, n, m)]

    # Không để cụm cuối lẻ đúng 1 client (vì SecAgg cần ít nhất 2 client/nhóm)
    if len(cac_cum) >= 2 and len(cac_cum[-1]) == 1:
        cac_cum[-2].extend(cac_cum[-1])
        cac_cum.pop()

    return cac_cum


def loc_trimmed_mean(ma_tran_cum: np.ndarray, ty_le_cat: float = 0.2) -> np.ndarray:
    """Coordinate-wise Trimmed Mean trên ma trận đại diện cụm (K_cum, D)."""
    so_cum = ma_tran_cum.shape[0]
    if so_cum <= 2:
        return np.mean(ma_tran_cum, axis=0)

    k_cat = int(np.floor(ty_le_cat * so_cum))
    k_cat = min(k_cat, (so_cum - 1) // 2)
    if k_cat == 0:
        return np.mean(ma_tran_cum, axis=0)

    da_sap_xep = np.sort(ma_tran_cum, axis=0)
    return np.mean(da_sap_xep[k_cat : so_cum - k_cat], axis=0)


def loc_median(ma_tran_cum: np.ndarray) -> np.ndarray:
    """Coordinate-wise Median trên ma trận đại diện cụm (K_cum, D)."""
    return np.median(ma_tran_cum, axis=0)


class PhongThuSHARE:
    """
    Tái lập cơ chế SHARE (Velicheti et al., 2021):
    1. Lặp lại `so_lan_phan_cum` (R) lượt chia cụm ngẫu nhiên (Random Reclustering).
    2. Trong mỗi cụm, gọi SecAgg hộp đen để máy chủ chỉ nhận đại diện cụm.
    3. Áp dụng Trimmed Mean hoặc Median lên các đại diện cụm, rồi lấy trung bình qua R lượt.
    """

    ten: str = "share"
    can_global_state: bool = False

    def __init__(
        self,
        kich_thuoc_cum: int = 2,
        so_lan_phan_cum: int = 1,
        thuat_toan_loc: str = "trimmed_mean",
        ty_le_cat: float = 0.2,
        seed: int = 42,
    ) -> None:
        if kich_thuoc_cum < 2:
            raise ValueError("kich_thuoc_cum phải >= 2 để tương thích SecAgg.")
        if so_lan_phan_cum < 1:
            raise ValueError("so_lan_phan_cum (R) phải >= 1.")

        loc = thuat_toan_loc.strip().lower()
        if loc not in {"trimmed_mean", "median"}:
            raise ValueError("thuat_toan_loc chỉ hỗ trợ 'trimmed_mean' hoặc 'median'.")
        if not (0.0 <= ty_le_cat < 0.5):
            raise ValueError("ty_le_cat phải nằm trong [0.0, 0.5).")

        self.kich_thuoc_cum = int(kich_thuoc_cum)
        self.so_lan_phan_cum = int(so_lan_phan_cum)
        self.thuat_toan_loc = loc
        self.ty_le_cat = float(ty_le_cat)
        self.seed = int(seed)

    def tong_hop(
        self,
        client_ids: List[int],
        danh_sach_delta: List[Dict[str, torch.Tensor]],
        danh_sach_so_mau: List[int],
        khoa_float: List[str],
        vong_hoc: int,
        secagg: Optional[GiaoThucSecAgg] = None,
        dung_trong_so_mau: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
        if not client_ids:
            raise ValueError("Danh sách client rỗng.")

        anh_xa_idx = {cid: idx for idx, cid in enumerate(client_ids)}
        rng = np.random.default_rng(self.seed + vong_hoc * 7919)

        tong_byte_len = 0.0
        tong_byte_xuong = 0.0
        tong_dh_s = 0.0
        tong_mask_s = 0.0
        tong_agg_s = 0.0
        tong_loc_s = 0.0

        cac_vec_sau_luot: List[np.ndarray] = []

        for luot in range(self.so_lan_phan_cum):
            cac_cum = chia_cum_ngau_nhien(client_ids, self.kich_thuoc_cum, rng)
            cac_dai_dien_cum: List[np.ndarray] = []

            for idx_cum, cum in enumerate(cac_cum):
                deltas_cum = [danh_sach_delta[anh_xa_idx[cid]] for cid in cum]
                so_mau_cum = [danh_sach_so_mau[anh_xa_idx[cid]] for cid in cum]

                # Mỗi lượt reclustering và mỗi cụm có mã nhóm duy nhất -> seed mặt nạ độc lập
                ma_nhom = luot * 10000 + idx_cum
                if secagg is not None:
                    delta_cum, tk = secagg.tong_hop_an_toan(
                        client_ids=cum,
                        danh_sach_delta=deltas_cum,
                        danh_sach_so_mau=so_mau_cum,
                        khoa_float=khoa_float,
                        vong_hoc=vong_hoc,
                        ma_nhom=ma_nhom,
                        dung_trong_so_mau=dung_trong_so_mau,
                    )
                else:
                    delta_cum, tk = tong_hop_khong_ma_hoa(
                        danh_sach_delta=deltas_cum,
                        danh_sach_so_mau=so_mau_cum,
                        khoa_float=khoa_float,
                        dung_trong_so_mau=dung_trong_so_mau,
                    )

                tong_byte_len += tk["byte_len"]
                tong_byte_xuong += tk["byte_xuong"]
                tong_dh_s += tk["thoi_gian_dh_s"]
                tong_mask_s += tk["thoi_gian_mask_s"]
                tong_agg_s += tk["thoi_gian_tong_hop_s"]

                cac_dai_dien_cum.append(lam_phang_delta(delta_cum, khoa_float).astype(np.float64))

            t_loc = time.perf_counter()
            ma_tran_cum = np.stack(cac_dai_dien_cum, axis=0)
            if self.thuat_toan_loc == "trimmed_mean":
                vec_luot = loc_trimmed_mean(ma_tran_cum, ty_le_cat=self.ty_le_cat)
            else:
                vec_luot = loc_median(ma_tran_cum)
            tong_loc_s += time.perf_counter() - t_loc

            cac_vec_sau_luot.append(vec_luot)

        vec_cuoi = np.mean(np.stack(cac_vec_sau_luot, axis=0), axis=0).astype(np.float32)
        delta_toan_cuc = phuc_hoi_delta(vec_cuoi, danh_sach_delta[0], khoa_float)

        return delta_toan_cuc, {
            "byte_len": tong_byte_len,
            "byte_xuong": tong_byte_xuong,
            "thoi_gian_dh_s": tong_dh_s,
            "thoi_gian_mask_s": tong_mask_s,
            "thoi_gian_tong_hop_s": tong_agg_s,
            "thoi_gian_phong_thu_s": tong_loc_s,
            "client_bi_loai": [],
        }