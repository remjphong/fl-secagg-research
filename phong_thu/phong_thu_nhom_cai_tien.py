import time
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from danh_gia.danh_gia_mo_hinh import danh_gia_clean_accuracy
from loi_he_thong.secagg import (
    GiaoThucSecAgg,
    ap_dung_delta,
    lam_phang_delta,
    phuc_hoi_delta,
    tong_hop_khong_ma_hoa,
)
from phong_thu.fedgt_defense import tao_ma_tran_fedgt
from phong_thu.share_clustering import chia_cum_ngau_nhien


def giai_ma_bp_co_prior_rieng(
    A: np.ndarray,
    syndrome: np.ndarray,
    priors: np.ndarray,
    ty_le_duong_tinh_gia: float = 0.05,
    ty_le_am_tinh_gia: float = 0.05,
    so_vong_lap: int = 30,
) -> np.ndarray:
    """
    Sum-Product Belief Propagation mở rộng cho phép mỗi client có xác suất tiên nghiệm
    riêng (ví dụ: client neo sạch có prior thấp, client từ cụm bất thường có prior cao).
    """
    m, n = A.shape
    p_vec = np.clip(priors.astype(np.float64), 1e-4, 1.0 - 1e-4)
    q_fp = float(np.clip(ty_le_duong_tinh_gia, 1e-4, 0.49))
    q_fn = float(np.clip(ty_le_am_tinh_gia, 1e-4, 0.49))

    nhom_cua_client = [np.where(A[:, j] == 1)[0].tolist() for j in range(n)]
    client_cua_nhom = [np.where(A[i, :] == 1)[0].tolist() for i in range(m)]

    msg_v2c: Dict[Tuple[int, int], float] = {}
    msg_c2v: Dict[Tuple[int, int], float] = {}
    for i in range(m):
        for j in client_cua_nhom[i]:
            msg_v2c[(j, i)] = float(p_vec[j])
            msg_c2v[(i, j)] = 0.5

    for _ in range(so_vong_lap):
        for i in range(m):
            t_i = int(syndrome[i])
            like_sach = q_fp if t_i == 1 else (1.0 - q_fp)
            like_doc = (1.0 - q_fn) if t_i == 1 else q_fn

            thanh_vien = client_cua_nhom[i]
            xs_sach = [1.0 - msg_v2c[(k, i)] for k in thanh_vien]
            for idx_j, j in enumerate(thanh_vien):
                tich_sach = 1.0
                for idx_k, val in enumerate(xs_sach):
                    if idx_k != idx_j:
                        tich_sach *= val
                like_1 = like_doc
                like_0 = like_sach * tich_sach + like_doc * (1.0 - tich_sach)
                mau = like_0 + like_1
                msg_c2v[(i, j)] = (like_1 / mau) if mau > 0 else 0.5

        for j in range(n):
            p_j = float(p_vec[j])
            cac_nhom = nhom_cua_client[j]
            for i in cac_nhom:
                w1 = p_j
                w0 = 1.0 - p_j
                for i_khac in cac_nhom:
                    if i_khac == i:
                        continue
                    r = msg_c2v[(i_khac, j)]
                    w1 *= r
                    w0 *= (1.0 - r)
                mau = w0 + w1
                msg_v2c[(j, i)] = float(np.clip(w1 / mau, 1e-6, 1.0 - 1e-6)) if mau > 0 else p_j

    hau_nghiem = np.zeros(n, dtype=np.float64)
    for j in range(n):
        p_j = float(p_vec[j])
        w1 = p_j
        w0 = 1.0 - p_j
        for i in nhom_cua_client[j]:
            r = msg_c2v[(i, j)]
            w1 *= r
            w0 *= (1.0 - r)
        mau = w0 + w1
        hau_nghiem[j] = (w1 / mau) if mau > 0 else p_j

    return hau_nghiem


class PhongThuNhomCaiTien:
    """
    Cơ chế phòng thủ cải tiến: Kiểm thử nhóm thích ứng 2 giai đoạn có trạng thái
    (Stateful Two-Stage Adaptive Group Testing) tương thích hoàn toàn với SecAgg:
    - Cách ly dài hạn (Quarantine) các client độc hại đã bị xác nhận qua các vòng.
    - Giai đoạn 1: Sàng lọc nhanh bằng phân cụm tách rời (chi phí đúng 1x SecAgg).
      Nếu không phát hiện cụm bất thường -> gộp trực tiếp đại diện cụm, không tốn thêm SecAgg.
    - Giai đoạn 2 (chỉ kích hoạt khi có bất thường): Chạy Group Testing chồng lấn có mục tiêu
      trên tập nghi phạm + client neo sạch, giải mã BP với prior riêng để loại đúng kẻ tấn công.
    """

    ten: str = "cai_tien"

    def __init__(
        self,
        ham_tao_mo_hinh: Optional[Callable[[], nn.Module]] = None,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        che_do_kiem_thu: str = "ket_hop",
        kich_thuoc_cum_g1: int = 2,
        kich_thuoc_nhom_g2: int = 2,
        ty_le_nhom_g2: float = 1.25,
        so_neo_sach: int = 2,
        nguong_sut_acc: float = 3.0,
        ty_le_tang_loss: float = 1.5,
        ty_le_norm_toi_da: float = 1.6,
        nguong_cosine: float = 0.3,
        nguong_loai_vong: float = 0.5,
        nguong_cach_ly_nhanh: float = 0.85,
        so_lan_de_cach_ly: int = 2,
        he_so_ema_uy_tin: float = 0.6,
        prior_nghi_pham: float = 0.35,
        prior_neo_sach: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.che_do_kiem_thu = che_do_kiem_thu.strip().lower()
        if self.che_do_kiem_thu not in {"validation", "cap_nhat", "ket_hop"}:
            raise ValueError("che_do_kiem_thu phải là 'validation', 'cap_nhat' hoặc 'ket_hop'.")

        self.ham_tao_mo_hinh = ham_tao_mo_hinh
        self.val_loader = val_loader
        self.device = device if device is not None else torch.device("cpu")
        self.can_global_state = self.che_do_kiem_thu in {"validation", "ket_hop"}
        if self.can_global_state and (self.ham_tao_mo_hinh is None or self.val_loader is None):
            raise ValueError(
                f"Chế độ '{self.che_do_kiem_thu}' yêu cầu truyền ham_tao_mo_hinh và val_loader."
            )

        self.kich_thuoc_cum_g1 = max(2, int(kich_thuoc_cum_g1))
        self.kich_thuoc_nhom_g2 = max(2, int(kich_thuoc_nhom_g2))
        self.ty_le_nhom_g2 = float(ty_le_nhom_g2)
        self.so_neo_sach = max(1, int(so_neo_sach))

        self.nguong_sut_acc = float(nguong_sut_acc)
        self.ty_le_tang_loss = float(ty_le_tang_loss)
        self.ty_le_norm_toi_da = float(ty_le_norm_toi_da)
        self.nguong_cosine = float(nguong_cosine)

        self.nguong_loai_vong = float(nguong_loai_vong)
        self.nguong_cach_ly_nhanh = float(nguong_cach_ly_nhanh)
        self.so_lan_de_cach_ly = max(1, int(so_lan_de_cach_ly))
        self.he_so_ema_uy_tin = float(he_so_ema_uy_tin)
        self.prior_nghi_pham = float(prior_nghi_pham)
        self.prior_neo_sach = float(prior_neo_sach)
        self.seed = int(seed)

        # Trạng thái uy tín duy trì xuyên suốt các vòng huấn luyện
        self.diem_nghi_ngo: Dict[int, float] = {}
        self.so_lan_bi_gan_co: Dict[int, int] = {}
        self.danh_sach_cach_ly: Set[int] = set()

    def _danh_gia_validation_nhom(
        self,
        cac_delta_nhom: List[Dict[str, torch.Tensor]],
        global_state: Dict[str, torch.Tensor],
        acc_nen: Optional[float] = None,
        loss_nen: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Kiểm thử các đại diện nhóm trên tập validation sạch tại server."""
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

        k_ref = max(1, int(np.floor(m * 0.3)))
        acc_top = float(np.median(np.sort(val_accs)[-k_ref:]))
        loss_top = float(np.median(np.sort(val_losses)[:k_ref])) + 1e-12

        # Kết hợp mốc từ nhóm tốt nhất và mô hình toàn cục vòng trước (tránh hỏng khi 100% cụm bị nhiễm)
        acc_moc = max(acc_top, acc_nen) if acc_nen is not None else acc_top
        loss_moc = min(loss_top, loss_nen) if (loss_nen is not None and np.isfinite(loss_nen)) else loss_top

        syndrome = np.zeros(m, dtype=np.int8)
        for i in range(m):
            bi_sut_acc = (acc_moc - val_accs[i]) > self.nguong_sut_acc
            bi_tang_loss = (not np.isfinite(val_losses[i])) or (
                val_losses[i] > loss_moc * self.ty_le_tang_loss
            )
            if bi_sut_acc or bi_tang_loss:
                syndrome[i] = 1

        return syndrome, acc_moc, loss_moc

    def _danh_gia_cap_nhat_nhom(
        self,
        cac_delta_nhom: List[Dict[str, torch.Tensor]],
        khoa_float: List[str],
    ) -> np.ndarray:
        """Kiểm tra bất thường theo L2-norm và Cosine giữa các vectơ đại diện nhóm."""
        ma_tran = np.stack(
            [lam_phang_delta(d, khoa_float).astype(np.float64) for d in cac_delta_nhom],
            axis=0,
        )
        m = ma_tran.shape[0]
        if m <= 1:
            return np.zeros(m, dtype=np.int8)

        norms = np.linalg.norm(ma_tran, axis=1)
        k_ref = max(1, int(np.floor(m * 0.3)))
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

    def _kiem_thu_nhom(
        self,
        cac_delta_nhom: List[Dict[str, torch.Tensor]],
        khoa_float: List[str],
        global_state: Optional[Dict[str, torch.Tensor]],
        acc_nen: Optional[float] = None,
        loss_nen: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[float], Optional[float]]:
        if self.che_do_kiem_thu == "cap_nhat":
            return self._danh_gia_cap_nhat_nhom(cac_delta_nhom, khoa_float), acc_nen, loss_nen

        if global_state is None:
            raise ValueError(f"Chế độ '{self.che_do_kiem_thu}' yêu cầu global_state.")
        s_val, acc_moc, loss_moc = self._danh_gia_validation_nhom(
            cac_delta_nhom, global_state, acc_nen=acc_nen, loss_nen=loss_nen
        )
        if self.che_do_kiem_thu == "validation":
            return s_val, acc_moc, loss_moc

        s_upd = self._danh_gia_cap_nhat_nhom(cac_delta_nhom, khoa_float)
        return np.maximum(s_val, s_upd), acc_moc, loss_moc

    def _goi_tong_hop_nhom(
        self,
        cids_nhom: List[int],
        deltas_nhom: List[Dict[str, torch.Tensor]],
        so_mau_nhom: List[int],
        khoa_float: List[str],
        vong_hoc: int,
        ma_nhom: int,
        secagg: Optional[GiaoThucSecAgg],
        dung_trong_so_mau: bool,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        if secagg is not None:
            return secagg.tong_hop_an_toan(
                client_ids=cids_nhom,
                danh_sach_delta=deltas_nhom,
                danh_sach_so_mau=so_mau_nhom,
                khoa_float=khoa_float,
                vong_hoc=vong_hoc,
                ma_nhom=ma_nhom,
                dung_trong_so_mau=dung_trong_so_mau,
            )
        return tong_hop_khong_ma_hoa(
            danh_sach_delta=deltas_nhom,
            danh_sach_so_mau=so_mau_nhom,
            khoa_float=khoa_float,
            dung_trong_so_mau=dung_trong_so_mau,
        )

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
        if len(client_ids) < 2:
            raise ValueError("Cần ít nhất 2 client tham gia để bảo toàn SecAgg.")

        anh_xa_idx = {cid: idx for idx, cid in enumerate(client_ids)}
        rng = np.random.default_rng(self.seed + vong_hoc * 6151)

        tong_byte_len = 0.0
        tong_byte_xuong = 0.0
        tong_dh_s = 0.0
        tong_mask_s = 0.0
        tong_agg_s = 0.0
        tong_def_s = 0.0

        # --- Bước 0: Loại ngay các client đã bị cách ly từ những vòng trước ---
        client_cach_ly_vong = [cid for cid in client_ids if cid in self.danh_sach_cach_ly]
        client_hoat_dong = [cid for cid in client_ids if cid not in self.danh_sach_cach_ly]

        # Luôn giữ tối thiểu 2 client có điểm nghi ngờ thấp nhất cho SecAgg
        if len(client_hoat_dong) < 2:
            sap_xep_uy_tin = sorted(client_ids, key=lambda c: self.diem_nghi_ngo.get(c, 0.2))
            client_hoat_dong = sap_xep_uy_tin[:2]
            client_cach_ly_vong = [cid for cid in client_ids if cid not in client_hoat_dong]

        # Đo mốc nền của mô hình toàn cục vòng trước (dùng chống trường hợp 100% cụm bị nhiễm)
        acc_nen: Optional[float] = None
        loss_nen: Optional[float] = None
        if self.can_global_state and global_state is not None:
            t_nen = time.perf_counter()
            model_tam = self.ham_tao_mo_hinh().to(self.device)  # type: ignore[misc]
            model_tam.load_state_dict(global_state)
            kq_nen = danh_gia_clean_accuracy(model_tam, self.val_loader, self.device)  # type: ignore[arg-type]
            # Ở vòng 1 mô hình khởi tạo ngẫu nhiên (~10%) nên chưa dùng làm mốc chặn trên
            if vong_hoc > 1:
                acc_nen = kq_nen["clean_acc"]
                loss_nen = kq_nen["clean_loss"]
            tong_def_s += time.perf_counter() - t_nen

        # --- Giai đoạn 1: Sàng lọc nhanh bằng phân cụm tách rời (1x chi phí SecAgg) ---
        cac_cum_g1 = chia_cum_ngau_nhien(client_hoat_dong, self.kich_thuoc_cum_g1, rng)
        cac_delta_g1: List[Dict[str, torch.Tensor]] = []
        trong_so_cum_g1: List[float] = []

        for idx_cum, cum in enumerate(cac_cum_g1):
            deltas_c = [danh_sach_delta[anh_xa_idx[cid]] for cid in cum]
            so_mau_c = [danh_sach_so_mau[anh_xa_idx[cid]] for cid in cum]
            delta_c, tk = self._goi_tong_hop_nhom(
                cids_nhom=cum,
                deltas_nhom=deltas_c,
                so_mau_nhom=so_mau_c,
                khoa_float=khoa_float,
                vong_hoc=vong_hoc,
                ma_nhom=idx_cum,
                secagg=secagg,
                dung_trong_so_mau=dung_trong_so_mau,
            )
            tong_byte_len += tk["byte_len"]
            tong_byte_xuong += tk["byte_xuong"]
            tong_dh_s += tk["thoi_gian_dh_s"]
            tong_mask_s += tk["thoi_gian_mask_s"]
            tong_agg_s += tk["thoi_gian_tong_hop_s"]

            cac_delta_g1.append(delta_c)
            trong_so_cum_g1.append(float(sum(so_mau_c)) if dung_trong_so_mau else float(len(cum)))

        t_g1 = time.perf_counter()
        syndrome_g1, acc_moc_g1, loss_moc_g1 = self._kiem_thu_nhom(
            cac_delta_nhom=cac_delta_g1,
            khoa_float=khoa_float,
            global_state=global_state,
            acc_nen=acc_nen,
            loss_nen=loss_nen,
        )
        tong_def_s += time.perf_counter() - t_g1

        # Đường nhanh (Fast Path): Tất cả cụm tách rời đều sạch -> gộp trực tiếp, KHÔNG tốn thêm SecAgg!
        if int(syndrome_g1.sum()) == 0:
            t_merge = time.perf_counter()
            w_arr = np.asarray(trong_so_cum_g1, dtype=np.float64)
            w_arr = w_arr / float(w_arr.sum())
            vec_tong = np.zeros_like(lam_phang_delta(cac_delta_g1[0], khoa_float), dtype=np.float64)
            for w_c, delta_c in zip(w_arr, cac_delta_g1):
                vec_tong += w_c * lam_phang_delta(delta_c, khoa_float).astype(np.float64)
            delta_toan_cuc = phuc_hoi_delta(vec_tong.astype(np.float32), danh_sach_delta[0], khoa_float)

            # Giảm nhẹ điểm nghi ngờ cho các client đã qua vòng sạch
            for cid in client_hoat_dong:
                cu = self.diem_nghi_ngo.get(cid, 0.2)
                self.diem_nghi_ngo[cid] = (1.0 - self.he_so_ema_uy_tin) * cu
            tong_agg_s += time.perf_counter() - t_merge

            return delta_toan_cuc, {
                "byte_len": tong_byte_len,
                "byte_xuong": tong_byte_xuong,
                "thoi_gian_dh_s": tong_dh_s,
                "thoi_gian_mask_s": tong_mask_s,
                "thoi_gian_tong_hop_s": tong_agg_s,
                "thoi_gian_phong_thu_s": tong_def_s,
                "client_bi_loai": sorted(client_cach_ly_vong),
                "kich_hoat_g2": False,
            }

        # --- Giai đoạn 2: Truy vết chồng lấn có mục tiêu (chỉ chạy khi Giai đoạn 1 báo động) ---
        nghi_pham: List[int] = []
        client_sach_g1: List[int] = []
        for idx_cum, cum in enumerate(cac_cum_g1):
            if syndrome_g1[idx_cum] == 1:
                nghi_pham.extend(cum)
            else:
                client_sach_g1.extend(cum)

        # Lấy thêm client neo sạch từ các cụm sạch của G1 để tăng tỷ lệ nhóm sạch trong ma trận A
        neo_sach = client_sach_g1[: min(self.so_neo_sach, len(client_sach_g1))]
        tap_kiem_thu_g2 = nghi_pham + neo_sach

        # Nếu tập kiểm thử G2 < 3 client thì không thể chia chồng lấn -> dùng thẳng cụm sạch G1
        client_bi_loai_g2: Set[int] = set()
        if len(tap_kiem_thu_g2) >= 3:
            n_g2 = len(tap_kiem_thu_g2)
            w_g2 = min(self.kich_thuoc_nhom_g2, n_g2 - 1)
            so_to_hop_toi_da = (n_g2 * (n_g2 - 1)) // 2 if w_g2 == 2 else n_g2 * 2
            m_g2 = min(max(n_g2, int(round(n_g2 * self.ty_le_nhom_g2))), so_to_hop_toi_da)

            A_g2 = tao_ma_tran_fedgt(
                n_clients=n_g2,
                so_nhom=m_g2,
                kich_thuoc_nhom=w_g2,
                seed=self.seed + vong_hoc * 9199,
            )

            cac_delta_g2: List[Dict[str, torch.Tensor]] = []
            for i in range(A_g2.shape[0]):
                vi_tri = np.where(A_g2[i] == 1)[0].tolist()
                cids_n = [tap_kiem_thu_g2[pos] for pos in vi_tri]
                deltas_n = [danh_sach_delta[anh_xa_idx[cid]] for cid in cids_n]
                so_mau_n = [danh_sach_so_mau[anh_xa_idx[cid]] for cid in cids_n]

                delta_g, tk = self._goi_tong_hop_nhom(
                    cids_nhom=cids_n,
                    deltas_nhom=deltas_n,
                    so_mau_nhom=so_mau_n,
                    khoa_float=khoa_float,
                    vong_hoc=vong_hoc,
                    ma_nhom=1000 + i,
                    secagg=secagg,
                    dung_trong_so_mau=dung_trong_so_mau,
                )
                tong_byte_len += tk["byte_len"]
                tong_byte_xuong += tk["byte_xuong"]
                tong_dh_s += tk["thoi_gian_dh_s"]
                tong_mask_s += tk["thoi_gian_mask_s"]
                tong_agg_s += tk["thoi_gian_tong_hop_s"]
                cac_delta_g2.append(delta_g)

            t_bp = time.perf_counter()
            syndrome_g2, _, _ = self._kiem_thu_nhom(
                cac_delta_nhom=cac_delta_g2,
                khoa_float=khoa_float,
                global_state=global_state,
                acc_nen=acc_moc_g1,
                loss_nen=loss_moc_g1,
            )

            # Gán prior không đồng nhất: nghi phạm có prior cao, neo sạch có prior thấp
            priors_g2 = np.array(
                [
                    max(self.prior_nghi_pham, self.diem_nghi_ngo.get(cid, self.prior_nghi_pham))
                    if cid in nghi_pham
                    else self.prior_neo_sach
                    for cid in tap_kiem_thu_g2
                ],
                dtype=np.float64,
            )

            if int(syndrome_g2.sum()) > 0:
                hau_nghiem = giai_ma_bp_co_prior_rieng(
                    A=A_g2,
                    syndrome=syndrome_g2,
                    priors=priors_g2,
                )
                for pos, cid in enumerate(tap_kiem_thu_g2):
                    p_moi = float(hau_nghiem[pos])
                    p_cu = self.diem_nghi_ngo.get(cid, 0.2)
                    self.diem_nghi_ngo[cid] = (
                        (1.0 - self.he_so_ema_uy_tin) * p_cu + self.he_so_ema_uy_tin * p_moi
                    )
                    if p_moi > self.nguong_loai_vong:
                        client_bi_loai_g2.add(cid)
                        self.so_lan_bi_gan_co[cid] = self.so_lan_bi_gan_co.get(cid, 0) + 1
                        if (
                            p_moi >= self.nguong_cach_ly_nhanh
                            or self.so_lan_bi_gan_co[cid] >= self.so_lan_de_cach_ly
                        ):
                            self.danh_sach_cach_ly.add(cid)
            tong_def_s += time.perf_counter() - t_bp
        else:
            client_bi_loai_g2.update(nghi_pham)

        # Tổng hợp danh sách sạch cuối vòng (luôn giữ tối thiểu 2 client cho SecAgg)
        tap_loai_vong = set(client_cach_ly_vong) | client_bi_loai_g2
        client_sach_cuoi = [cid for cid in client_ids if cid not in tap_loai_vong]
        if len(client_sach_cuoi) < 2:
            sap_xep = sorted(client_ids, key=lambda c: self.diem_nghi_ngo.get(c, 0.2))
            client_sach_cuoi = sap_xep[:2]
            tap_loai_vong = set(client_ids) - set(client_sach_cuoi)

        deltas_sach = [danh_sach_delta[anh_xa_idx[cid]] for cid in client_sach_cuoi]
        so_mau_sach = [danh_sach_so_mau[anh_xa_idx[cid]] for cid in client_sach_cuoi]

        delta_toan_cuc, tk_cuoi = self._goi_tong_hop_nhom(
            cids_nhom=client_sach_cuoi,
            deltas_nhom=deltas_sach,
            so_mau_nhom=so_mau_sach,
            khoa_float=khoa_float,
            vong_hoc=vong_hoc,
            ma_nhom=9999,
            secagg=secagg,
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
            "thoi_gian_phong_thu_s": tong_def_s,
            "client_bi_loai": sorted(tap_loai_vong),
            "kich_hoat_g2": True,
        }