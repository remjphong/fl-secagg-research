import time
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from danh_gia.danh_gia_mo_hinh import danh_gia_clean_accuracy
from loi_he_thong.secagg import (
    GiaoThucSecAgg,
    ap_dung_delta,
    lam_phang_delta,
    tong_hop_khong_ma_hoa,
)


def tao_ma_tran_fedgt(
    n_clients: int,
    so_nhom: int,
    kich_thuoc_nhom: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Xây dựng ma trận nhị phân phân bổ nhóm chồng lấn A (m x n):
    - Mỗi hàng (nhóm) có đúng kich_thuoc_nhom >= 2 client (bảo toàn SecAgg).
    - Cân bằng bậc cột (mỗi client tham gia số nhóm gần bằng nhau) và tránh trùng hàng.
    """
    n = int(n_clients)
    m = int(so_nhom)
    w = int(kich_thuoc_nhom)

    if n < 3:
        raise ValueError("FedGT cần ít nhất 3 client để chia nhóm chồng lấn.")
    if w < 2 or w >= n:
        raise ValueError(f"kich_thuoc_nhom ({w}) phải thỏa 2 <= w < n ({n}).")

    rng = np.random.default_rng(seed)
    A = np.zeros((m, n), dtype=np.int8)
    bac_cot = np.zeros(n, dtype=np.int64)
    hang_da_dung = set()

    for i in range(m):
        hang_chon = None
        for _ in range(50):
            nhieu = rng.random(n) * 0.5
            uu_tien = np.argsort(bac_cot + nhieu)
            ung_vien = tuple(sorted(uu_tien[:w].tolist()))
            if ung_vien not in hang_da_dung:
                hang_chon = ung_vien
                break
        if hang_chon is None:
            hang_chon = tuple(sorted(rng.choice(n, size=w, replace=False).tolist()))

        hang_da_dung.add(hang_chon)
        for j in hang_chon:
            A[i, j] = 1
            bac_cot[j] += 1

    return A


def giai_ma_bp_fedgt(
    A: np.ndarray,
    syndrome: np.ndarray,
    prior_doc_hai: float = 0.2,
    ty_le_duong_tinh_gia: float = 0.05,
    ty_le_am_tinh_gia: float = 0.05,
    so_vong_lap: int = 30,
) -> np.ndarray:
    """
    Giải mã xác suất hậu nghiệm P(x_j = 1 | t) cho từng client bằng Sum-Product
    Belief Propagation trên đồ thị hai phía xác định bởi ma trận nhóm A (m x n).
    """
    m, n = A.shape
    p = float(np.clip(prior_doc_hai, 1e-4, 1.0 - 1e-4))
    q_fp = float(np.clip(ty_le_duong_tinh_gia, 1e-4, 0.49))
    q_fn = float(np.clip(ty_le_am_tinh_gia, 1e-4, 0.49))

    nhom_cua_client = [np.where(A[:, j] == 1)[0].tolist() for j in range(n)]
    client_cua_nhom = [np.where(A[i, :] == 1)[0].tolist() for i in range(m)]

    msg_v2c: Dict[Tuple[int, int], float] = {}
    msg_c2v: Dict[Tuple[int, int], float] = {}
    for i in range(m):
        for j in client_cua_nhom[i]:
            msg_v2c[(j, i)] = p
            msg_c2v[(i, j)] = 0.5

    for _ in range(so_vong_lap):
        # 1. Thông điệp từ nút kiểm tra (nhóm i) -> nút biến (client j)
        for i in range(m):
            t_i = int(syndrome[i])
            like_nhom_sach = q_fp if t_i == 1 else (1.0 - q_fp)
            like_nhom_doc = (1.0 - q_fn) if t_i == 1 else q_fn

            thanh_vien = client_cua_nhom[i]
            xs_sach_tung_nguoi = [1.0 - msg_v2c[(k, i)] for k in thanh_vien]

            for idx_j, j in enumerate(thanh_vien):
                tich_sach_con_lai = 1.0
                for idx_k, val in enumerate(xs_sach_tung_nguoi):
                    if idx_k != idx_j:
                        tich_sach_con_lai *= val

                like_1 = like_nhom_doc
                like_0 = like_nhom_sach * tich_sach_con_lai + like_nhom_doc * (1.0 - tich_sach_con_lai)
                mau = like_0 + like_1
                msg_c2v[(i, j)] = (like_1 / mau) if mau > 0 else 0.5

        # 2. Thông điệp từ nút biến (client j) -> nút kiểm tra (nhóm i)
        for j in range(n):
            cac_nhom = nhom_cua_client[j]
            for i in cac_nhom:
                w1 = p
                w0 = 1.0 - p
                for i_khac in cac_nhom:
                    if i_khac == i:
                        continue
                    r = msg_c2v[(i_khac, j)]
                    w1 *= r
                    w0 *= (1.0 - r)
                mau = w0 + w1
                msg_v2c[(j, i)] = float(np.clip(w1 / mau, 1e-6, 1.0 - 1e-6)) if mau > 0 else p

    # Hậu nghiệm biên cuối cùng P(x_j = 1 | t)
    hau_nghiem = np.zeros(n, dtype=np.float64)
    for j in range(n):
        w1 = p
        w0 = 1.0 - p
        for i in nhom_cua_client[j]:
            r = msg_c2v[(i, j)]
            w1 *= r
            w0 *= (1.0 - r)
        mau = w0 + w1
        hau_nghiem[j] = (w1 / mau) if mau > 0 else p

    return hau_nghiem


class PhongThuFedGT:
    """
    Tái lập cơ chế FedGT (Xhemrishi et al., IEEE TIFS 2025):
    - Xếp các client vào m nhóm chồng lấn theo ma trận A.
    - Chạy SecAgg trong từng nhóm -> thu được m cập nhật tổng hợp nhóm.
    - Kiểm thử từng nhóm (bằng validation set ở server, phân tích cập nhật nhóm, hoặc kết hợp)
      để tạo vector hội chứng nhị phân t.
    - Giải mã Belief Propagation xác định client độc hại (FedGT-Delta hoặc FedGT-n_hat),
      loại bỏ rồi gọi SecAgg trên tập client sạch còn lại.
    """

    ten: str = "fedgt"

    def __init__(
        self,
        cau_hinh_fedgt: dict,
        ham_tao_mo_hinh: Optional[Callable[[], nn.Module]] = None,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        cfg = cau_hinh_fedgt.get("fedgt", cau_hinh_fedgt)
        self.so_nhom = int(cfg.get("so_nhom", 10))
        self.kich_thuoc_nhom = int(cfg.get("kich_thuoc_nhom", 3))
        self.che_do_kiem_thu = str(cfg.get("che_do_kiem_thu", "validation")).strip().lower()
        if self.che_do_kiem_thu not in {"validation", "cap_nhat", "ket_hop"}:
            raise ValueError("che_do_kiem_thu phải là 'validation', 'cap_nhat' hoặc 'ket_hop'.")

        self.ty_le_nhom_tham_chieu = float(cfg.get("ty_le_nhom_tham_chieu", 0.3))
        self.nguong_sut_acc = float(cfg.get("nguong_sut_acc", 3.0))
        self.ty_le_tang_loss = float(cfg.get("ty_le_tang_loss", 1.5))
        self.ty_le_norm_toi_da = float(cfg.get("ty_le_norm_toi_da", 1.6))
        self.nguong_cosine = float(cfg.get("nguong_cosine", 0.3))

        self.bien_the = str(cfg.get("bien_the", "fedgt_delta")).strip().lower()
        if self.bien_the not in {"fedgt_delta", "fedgt_nhat"}:
            raise ValueError("bien_the chỉ hỗ trợ 'fedgt_delta' hoặc 'fedgt_nhat'.")
        self.nguong_delta = float(cfg.get("nguong_delta", 0.5))
        self.so_client_loai_nhat = int(cfg.get("so_client_loai_nhat", 2))

        self.prior_doc_hai = float(cfg.get("prior_doc_hai", 0.2))
        self.ty_le_duong_tinh_gia = float(cfg.get("ty_le_duong_tinh_gia", 0.05))
        self.ty_le_am_tinh_gia = float(cfg.get("ty_le_am_tinh_gia", 0.05))
        self.so_vong_lap_bp = int(cfg.get("so_vong_lap_bp", 30))
        self.seed = int(cfg.get("seed", 42))

        self.ham_tao_mo_hinh = ham_tao_mo_hinh
        self.val_loader = val_loader
        self.device = device if device is not None else torch.device("cpu")

        self.can_global_state = self.che_do_kiem_thu in {"validation", "ket_hop"}
        if self.can_global_state and (self.ham_tao_mo_hinh is None or self.val_loader is None):
            raise ValueError(
                f"Chế độ '{self.che_do_kiem_thu}' yêu cầu truyền ham_tao_mo_hinh và val_loader."
            )

    def _kiem_thu_validation(
        self,
        cac_delta_nhom: List[Dict[str, torch.Tensor]],
        global_state: Dict[str, torch.Tensor],
    ) -> np.ndarray:
        """Đánh giá từng mô hình tổng hợp nhóm trên tập validation sạch tại server."""
        m = len(cac_delta_nhom)
        val_accs = np.zeros(m, dtype=np.float64)
        val_losses = np.zeros(m, dtype=np.float64)

        model_tam = self.ham_tao_mo_hinh().to(self.device)  # type: ignore[misc]
        for i, delta_g in enumerate(cac_delta_nhom):
            state_nhom = ap_dung_delta(global_state, delta_g, lr_server=1.0)
            model_tam.load_state_dict(state_nhom)
            kq = danh_gia_clean_accuracy(model_tam, self.val_loader, self.device)  # type: ignore[arg-type]
            val_accs[i] = kq["clean_acc"]
            val_losses[i] = kq["clean_loss"]

        # Lấy mốc tham chiếu từ top nhóm tốt nhất (ổn định kể cả khi >50% nhóm bị nhiễm)
        k_ref = max(2, int(np.floor(m * self.ty_le_nhom_tham_chieu)))
        top_acc_idx = np.argsort(val_accs)[-k_ref:]
        top_loss_idx = np.argsort(val_losses)[:k_ref]

        acc_moc = float(np.median(val_accs[top_acc_idx]))
        loss_moc = float(np.median(val_losses[top_loss_idx])) + 1e-12

        syndrome = np.zeros(m, dtype=np.int8)
        for i in range(m):
            bi_sut_acc = (acc_moc - val_accs[i]) > self.nguong_sut_acc
            bi_tang_loss = (not np.isfinite(val_losses[i])) or (
                val_losses[i] > loss_moc * self.ty_le_tang_loss
            )
            if bi_sut_acc or bi_tang_loss:
                syndrome[i] = 1
        return syndrome

    def _kiem_thu_cap_nhat(
        self,
        cac_delta_nhom: List[Dict[str, torch.Tensor]],
        khoa_float: List[str],
    ) -> np.ndarray:
        """Phát hiện nhóm bất thường trực tiếp trên không gian cập nhật nhóm (L2-norm & Cosine)."""
        ma_tran = np.stack(
            [lam_phang_delta(d, khoa_float).astype(np.float64) for d in cac_delta_nhom],
            axis=0,
        )
        m = ma_tran.shape[0]
        norms = np.linalg.norm(ma_tran, axis=1)

        k_ref = max(2, int(np.floor(m * self.ty_le_nhom_tham_chieu)))
        idx_ref = np.argsort(norms)[:k_ref]

        norm_moc = float(np.median(norms[idx_ref])) + 1e-12
        huong_moc = np.median(ma_tran[idx_ref], axis=0)
        norm_huong = float(np.linalg.norm(huong_moc)) + 1e-12

        cosines = np.array([
            float(np.dot(v, huong_moc) / ((np.linalg.norm(v) + 1e-12) * norm_huong))
            for v in ma_tran
        ])

        syndrome = np.zeros(m, dtype=np.int8)
        for i in range(m):
            if norms[i] > norm_moc * self.ty_le_norm_toi_da or cosines[i] < self.nguong_cosine:
                syndrome[i] = 1
        return syndrome

    def tong_hop(
        self,
        client_ids: List[int],
        danh_sach_delta: List[Dict[str, torch.Tensor]],
        danh_sach_so_mau: List[int],
        khoa_float: List[str],
        vong_hoc: int,
        secagg: Optional[GiaoThucSecAgg] = None,
        dung_trong_so_mau: bool = True,
        global_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
        n = len(client_ids)
        if n < 3:
            raise ValueError("FedGT cần ít nhất 3 client tham gia trong vòng.")

        w_nhom = min(self.kich_thuoc_nhom, n - 1)
        A = tao_ma_tran_fedgt(
            n_clients=n,
            so_nhom=self.so_nhom,
            kich_thuoc_nhom=w_nhom,
            seed=self.seed + vong_hoc * 3571,
        )

        tong_byte_len = 0.0
        tong_byte_xuong = 0.0
        tong_dh_s = 0.0
        tong_mask_s = 0.0
        tong_agg_s = 0.0

        # --- Giai đoạn 1: Chạy SecAgg trong từng nhóm chồng lấn ---
        cac_delta_nhom: List[Dict[str, torch.Tensor]] = []
        for i in range(A.shape[0]):
            vi_tri = np.where(A[i] == 1)[0].tolist()
            cids_nhom = [client_ids[idx] for idx in vi_tri]
            deltas_nhom = [danh_sach_delta[idx] for idx in vi_tri]
            so_mau_nhom = [danh_sach_so_mau[idx] for idx in vi_tri]

            if secagg is not None:
                delta_g, tk = secagg.tong_hop_an_toan(
                    client_ids=cids_nhom,
                    danh_sach_delta=deltas_nhom,
                    danh_sach_so_mau=so_mau_nhom,
                    khoa_float=khoa_float,
                    vong_hoc=vong_hoc,
                    ma_nhom=i,
                    dung_trong_so_mau=dung_trong_so_mau,
                )
            else:
                delta_g, tk = tong_hop_khong_ma_hoa(
                    danh_sach_delta=deltas_nhom,
                    danh_sach_so_mau=so_mau_nhom,
                    khoa_float=khoa_float,
                    dung_trong_so_mau=dung_trong_so_mau,
                )

            tong_byte_len += tk["byte_len"]
            tong_byte_xuong += tk["byte_xuong"]
            tong_dh_s += tk["thoi_gian_dh_s"]
            tong_mask_s += tk["thoi_gian_mask_s"]
            tong_agg_s += tk["thoi_gian_tong_hop_s"]
            cac_delta_nhom.append(delta_g)

        # --- Giai đoạn 2: Kiểm thử nhóm & Giải mã Belief Propagation ---
        t_gt = time.perf_counter()
        if self.che_do_kiem_thu == "validation":
            if global_state is None:
                raise ValueError("Chế độ 'validation' yêu cầu global_state.")
            syndrome = self._kiem_thu_validation(cac_delta_nhom, global_state)
        elif self.che_do_kiem_thu == "cap_nhat":
            syndrome = self._kiem_thu_cap_nhat(cac_delta_nhom, khoa_float)
        else:
            if global_state is None:
                raise ValueError("Chế độ 'ket_hop' yêu cầu global_state.")
            s_val = self._kiem_thu_validation(cac_delta_nhom, global_state)
            s_upd = self._kiem_thu_cap_nhat(cac_delta_nhom, khoa_float)
            syndrome = np.maximum(s_val, s_upd)

        if int(syndrome.sum()) == 0:
            # Không có nhóm nào bất thường -> toàn bộ client được coi là sạch
            hau_nghiem = np.zeros(n, dtype=np.float64)
            vi_tri_bi_loai: List[int] = []
        else:
            hau_nghiem = giai_ma_bp_fedgt(
                A=A,
                syndrome=syndrome,
                prior_doc_hai=self.prior_doc_hai,
                ty_le_duong_tinh_gia=self.ty_le_duong_tinh_gia,
                ty_le_am_tinh_gia=self.ty_le_am_tinh_gia,
                so_vong_lap=self.so_vong_lap_bp,
            )
            if self.bien_the == "fedgt_delta":
                vi_tri_bi_loai = np.where(hau_nghiem > self.nguong_delta)[0].tolist()
            else:
                k_loai = min(self.so_client_loai_nhat, n - 2)
                vi_tri_bi_loai = np.argsort(hau_nghiem)[-k_loai:].tolist() if k_loai > 0 else []

        # Luôn giữ lại tối thiểu 2 client sạch nhất để vòng SecAgg cuối cùng bảo toàn riêng tư
        tap_bi_loai = set(vi_tri_bi_loai)
        if n - len(tap_bi_loai) < 2:
            thu_tu_sach = np.argsort(hau_nghiem).tolist()
            giu_lai = set(thu_tu_sach[:2])
            tap_bi_loai = set(range(n)) - giu_lai

        vi_tri_sach = [idx for idx in range(n) if idx not in tap_bi_loai]
        client_bi_loai = [client_ids[idx] for idx in sorted(tap_bi_loai)]
        thoi_gian_gt = time.perf_counter() - t_gt

        # --- Giai đoạn 3: Tổng hợp SecAgg lần cuối trên tập client sạch ---
        cids_sach = [client_ids[idx] for idx in vi_tri_sach]
        deltas_sach = [danh_sach_delta[idx] for idx in vi_tri_sach]
        so_mau_sach = [danh_sach_so_mau[idx] for idx in vi_tri_sach]

        ma_nhom_cuoi = A.shape[0]
        if secagg is not None:
            delta_toan_cuc, tk_cuoi = secagg.tong_hop_an_toan(
                client_ids=cids_sach,
                danh_sach_delta=deltas_sach,
                danh_sach_so_mau=so_mau_sach,
                khoa_float=khoa_float,
                vong_hoc=vong_hoc,
                ma_nhom=ma_nhom_cuoi,
                dung_trong_so_mau=dung_trong_so_mau,
            )
        else:
            delta_toan_cuc, tk_cuoi = tong_hop_khong_ma_hoa(
                danh_sach_delta=deltas_sach,
                danh_sach_so_mau=so_mau_sach,
                khoa_float=khoa_float,
                dung_trong_so_mau=dung_trong_so_mau,
            )

        tong_byte_len += tk_cuoi["byte_len"]
        tong_byte_xuong += tk_cuoi["byte_xuong"]
        tong_dh_s += tk_cuoi["thoi_gian_dh_s"]
        tong_mask_s += tk_cuoi["thoi_gian_mask_s"]
        tong_agg_s += tk_cuoi["thoi_gian_tong_hop_s"]

        return delta_toan_cuc, {
            "byte_len": tong_byte_len,
            "byte_xuong": tong_byte_xuong,
            "thoi_gian_dh_s": tong_dh_s,
            "thoi_gian_mask_s": tong_mask_s,
            "thoi_gian_tong_hop_s": tong_agg_s,
            "thoi_gian_phong_thu_s": thoi_gian_gt,
            "client_bi_loai": client_bi_loai,
            "syndrome": syndrome.tolist(),
        }