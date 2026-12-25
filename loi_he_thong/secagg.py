import hashlib
import secrets
import time
from typing import Dict, List, Optional, Tuple
import warnings
import numpy as np
import torch


# Số nguyên tố an toàn 2048-bit chuẩn RFC 3526 Group 14 (IKE MODP), phần tử sinh g = 2
RFC3526_GROUP14_P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
    "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
    "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
    "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
    "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
    "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
    "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
    "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
    16,
)
RFC3526_G = 2
DH_KEY_BYTES = 256
INT64_MAX_SAFE = (1 << 62)  # Chừa biên an toàn để cộng nhiều client không tràn int64


def lay_khoa_float(state_dict: Dict[str, torch.Tensor]) -> List[str]:
    """Lấy danh sách các khóa kiểu số thực (trọng số, bias, BN running_mean/var)."""
    return [k for k, v in state_dict.items() if torch.is_floating_point(v)]


def tinh_delta_state(
    local_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
    khoa_float: List[str],
) -> Dict[str, torch.Tensor]:
    """Tính độ lệch cập nhật delta = w_local - w_global trên CPU float32."""
    return {
        k: local_state[k].detach().cpu().float() - global_state[k].detach().cpu().float()
        for k in khoa_float
    }


def lam_phang_delta(delta_dict: Dict[str, torch.Tensor], khoa_float: List[str]) -> np.ndarray:
    """Trải phẳng dict các tensor delta thành một vectơ 1D float32."""
    return np.concatenate(
        [delta_dict[k].detach().cpu().numpy().reshape(-1) for k in khoa_float]
    ).astype(np.float32, copy=False)


def phuc_hoi_delta(
    vec_1d: np.ndarray,
    template_state: Dict[str, torch.Tensor],
    khoa_float: List[str],
) -> Dict[str, torch.Tensor]:
    """Chuyển vectơ 1D ngược lại dict các tensor đúng shape của mô hình."""
    ket_qua: Dict[str, torch.Tensor] = {}
    vi_tri = 0
    for k in khoa_float:
        t = template_state[k]
        so_pt = t.numel()
        mang = vec_1d[vi_tri : vi_tri + so_pt].reshape(tuple(t.shape))
        ket_qua[k] = torch.from_numpy(mang.astype(np.float32, copy=True))
        vi_tri += so_pt
    if vi_tri != len(vec_1d):
        raise ValueError(f"Kích thước vectơ ({len(vec_1d)}) không khớp mô hình ({vi_tri}).")
    return ket_qua


def ap_dung_delta(
    global_state: Dict[str, torch.Tensor],
    delta_dict: Dict[str, torch.Tensor],
    lr_server: float = 1.0,
    int_buffers_clients: Optional[List[Dict[str, torch.Tensor]]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Cập nhật global_state bằng delta đã tổng hợp.
    - Với BatchNorm running_var: kẹp ngưỡng tối thiểu 1e-5 để tránh NaN khi có tấn công đảo dấu.
    - Với buffer số nguyên (vd: num_batches_tracked): lấy giá trị lớn nhất từ các client.
    """
    state_moi: Dict[str, torch.Tensor] = {}
    for k, v in global_state.items():
        if k in delta_dict:
            cap_nhat = v.detach().cpu().float() + float(lr_server) * delta_dict[k].detach().cpu().float()
            if k.endswith("running_var"):
                cap_nhat = cap_nhat.clamp_min(1e-5)
            state_moi[k] = cap_nhat.to(dtype=v.dtype)
        elif int_buffers_clients and k in int_buffers_clients[0]:
            max_val = max(int(buf[k].item()) for buf in int_buffers_clients)
            state_moi[k] = torch.tensor(max_val, dtype=v.dtype)
        else:
            state_moi[k] = v.detach().cpu().clone()
    return state_moi


def kich_thuoc_state_bytes(state_dict: Dict[str, torch.Tensor]) -> int:
    """Tính đúng số bytes của toàn bộ state_dict."""
    return sum(t.numel() * t.element_size() for t in state_dict.values())


def tong_hop_khong_ma_hoa(
    danh_sach_delta: List[Dict[str, torch.Tensor]],
    danh_sach_so_mau: List[int],
    khoa_float: List[str],
    dung_trong_so_mau: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Tổng hợp FedAvg thông thường (float32 trực tiếp, không qua SecAgg) để đối chứng."""
    if not danh_sach_delta:
        raise ValueError("Danh sách cập nhật rỗng.")

    if dung_trong_so_mau:
        trong_so = np.array(danh_sach_so_mau, dtype=np.float64)
    else:
        trong_so = np.ones(len(danh_sach_delta), dtype=np.float64)
    tong_w = float(trong_so.sum())
    if tong_w <= 0:
        raise ValueError("Tổng trọng số phải > 0.")

    t0 = time.perf_counter()
    vecs = [lam_phang_delta(d, khoa_float) for d in danh_sach_delta]
    tong_vec = np.zeros(vecs[0].shape, dtype=np.float64)
    for w, vec in zip(trong_w_chuan := (trong_so / tong_w), vecs):
        tong_vec += w * vec.astype(np.float64)
    thoi_gian_tong_hop = time.perf_counter() - t0

    delta_tong = phuc_hoi_delta(tong_vec.astype(np.float32), danh_sach_delta[0], khoa_float)
    byte_payload_len = sum(v.nbytes + 4 for v in vecs)  # float32 payload + int32 so_mau

    return delta_tong, {
        "byte_len": float(byte_payload_len),
        "byte_xuong": 0.0,
        "thoi_gian_dh_s": 0.0,
        "thoi_gian_mask_s": 0.0,
        "thoi_gian_tong_hop_s": thoi_gian_tong_hop,
        "so_client_trong_nhom": float(len(danh_sach_delta)),
    }


class GiaoThucSecAgg:
    """
    Cài đặt Secure Aggregation dựa trên che giấu cộng cặp (Pairwise Additive Masking):
    - Trao đổi khóa Diffie-Hellman trên RFC 3526 Group 14 (2048-bit).
    - Mỗi cặp (u, v) dẫn xuất seed riêng theo (dh_secret, vong_hoc, ma_nhom, u, v) qua SHA-256.
    - Sinh mặt nạ bằng SHAKE256 (FIPS 202) hoặc PCG64 (khi cần debug nhanh).
    - Cộng/trừ mặt nạ chính xác trên vành mô-đun Z_{2^64} (numpy uint64) để triệt tiêu tuyệt đối.

    Lưu ý: Thiết kế theo dạng hộp đen theo nhóm để dùng lại trực tiếp cho FedAvg, SHARE và FedGT.
    Nếu `tai_tao_khoa_moi_vong=False`, khóa DH dài hạn được giữ lại giữa các vòng (nhanh hơn),
    nhưng seed mặt nạ vẫn luôn được băm lại mới theo `vong_hoc` và `ma_nhom`.
    """

    def __init__(
        self,
        scale_factor: int = 1 << 20,
        tai_tao_khoa_moi_vong: bool = False,
        dung_xof_shake256: bool = True,
    ) -> None:
        self.scale_factor = float(scale_factor)
        self.tai_tao_khoa_moi_vong = bool(tai_tao_khoa_moi_vong)
        self.dung_xof_shake256 = bool(dung_xof_shake256)

        self._khoa_bi_mat: Dict[int, int] = {}
        self._khoa_cong_khai: Dict[int, int] = {}
        self._bi_mat_cap: Dict[Tuple[int, int], bytes] = {}

    def _sinh_khoa_dh(self, cid: int) -> int:
        sk = secrets.randbelow(RFC3526_GROUP14_P - 3) + 2
        pk = pow(RFC3526_G, sk, RFC3526_GROUP14_P)
        self._khoa_bi_mat[cid] = sk
        self._khoa_cong_khai[cid] = pk
        return pk

    def _tao_mat_na(self, seed_bytes: bytes, so_phan_tu: int) -> np.ndarray:
        if self.dung_xof_shake256:
            buf = hashlib.shake_256(seed_bytes).digest(so_phan_tu * 8)
            return np.frombuffer(buf, dtype=np.uint64)
        seed_int = int.from_bytes(seed_bytes, "big")
        rng = np.random.default_rng(seed_int)
        return rng.integers(0, 1 << 64, size=so_phan_tu, dtype=np.uint64)

    def _luong_tu_hoa(self, vec: np.ndarray, he_so_trong_so: float) -> np.ndarray:
        """Chuyển float32 -> int64 fixed-point -> uint64 (hai's complement mod 2^64)."""
        if not np.all(np.isfinite(vec)):
            raise ValueError("Phát hiện giá trị NaN hoặc Inf trong cập nhật client.")
        gia_tri = vec.astype(np.float64) * he_so_trong_so * self.scale_factor
        max_abs = float(np.max(np.abs(gia_tri))) if gia_tri.size else 0.0
        if max_abs > INT64_MAX_SAFE:
            raise OverflowError(
                f"Giá trị lượng tử hóa ({max_abs:.3e}) vượt ngưỡng an toàn int64 "
                f"({INT64_MAX_SAFE:.3e}). Hãy giảm scale_factor hoặc kiểm tra hệ số scaling."
            )
        return np.rint(gia_tri).astype(np.int64).view(np.uint64)

    def tong_hop_an_toan(
        self,
        client_ids: List[int],
        danh_sach_delta: List[Dict[str, torch.Tensor]],
        danh_sach_so_mau: List[int],
        khoa_float: List[str],
        vong_hoc: int,
        ma_nhom: int = 0,
        dung_trong_so_mau: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Thực thi SecAgg trên một nhóm client và trả về (delta_trung_binh, thong_ke_chi_phi)."""
        so_client = len(client_ids)
        if so_client == 0:
            raise ValueError("Nhóm SecAgg rỗng.")
        if so_client != len(danh_sach_delta) or so_client != len(danh_sach_so_mau):
            raise ValueError("Độ dài client_ids, danh_sach_delta và danh_sach_so_mau không khớp.")
        if len(set(client_ids)) != so_client:
            raise ValueError("Nhóm SecAgg chứa client_id bị trùng lặp.")
        if so_client == 1:
            warnings.warn(
                f"Nhóm {ma_nhom} ở vòng {vong_hoc} chỉ có 1 client ({client_ids[0]}): "
                "SecAgg không đảm bảo che giấu cá nhân khi kích thước nhóm < 2."
            )

        if dung_trong_so_mau:
            trong_so = np.array(danh_sach_so_mau, dtype=np.float64)
        else:
            trong_so = np.ones(so_client, dtype=np.float64)
        tong_w = float(trong_so.sum())
        if tong_w <= 0:
            raise ValueError("Tổng trọng số của nhóm phải > 0.")

        # --- Bước 1: Thiết lập khóa Diffie-Hellman (AdvertiseKeys & Shared Secrets) ---
        t_dh_start = time.perf_counter()
        byte_dh_len = 0
        byte_dh_xuong = 0

        khoa_tam_sk: Dict[int, int] = {}
        khoa_tam_pk: Dict[int, int] = {}
        if self.tai_tao_khoa_moi_vong:
            for cid in client_ids:
                sk = secrets.randbelow(RFC3526_GROUP14_P - 3) + 2
                khoa_tam_sk[cid] = sk
                khoa_tam_pk[cid] = pow(RFC3526_G, sk, RFC3526_GROUP14_P)
                byte_dh_len += DH_KEY_BYTES
            byte_dh_xuong += so_client * (so_client - 1) * DH_KEY_BYTES
        else:
            for cid in client_ids:
                if cid not in self._khoa_bi_mat:
                    self._sinh_khoa_dh(cid)
                    byte_dh_len += DH_KEY_BYTES

        bi_mat_phien: Dict[Tuple[int, int], bytes] = {}
        sorted_ids = sorted(client_ids)
        for i in range(so_client):
            u = sorted_ids[i]
            for j in range(i + 1, so_client):
                v = sorted_ids[j]
                if self.tai_tao_khoa_moi_vong:
                    ss = pow(khoa_tam_pk[v], khoa_tam_sk[u], RFC3526_GROUP14_P)
                    bi_mat_phien[(u, v)] = ss.to_bytes(DH_KEY_BYTES, "big")
                else:
                    if (u, v) not in self._bi_mat_cap:
                        ss = pow(self._khoa_cong_khai[v], self._khoa_bi_mat[u], RFC3526_GROUP14_P)
                        self._bi_mat_cap[(u, v)] = ss.to_bytes(DH_KEY_BYTES, "big")
                        # Server chuyển tiếp khóa công khai giữa u và v lần đầu gặp nhau
                        byte_dh_xuong += 2 * DH_KEY_BYTES
                    bi_mat_phien[(u, v)] = self._bi_mat_cap[(u, v)]

        thoi_gian_dh = time.perf_counter() - t_dh_start

        # --- Bước 2: Lượng tử hóa & che giấu bằng mặt nạ cặp trên Z_{2^64} ---
        t_mask_start = time.perf_counter()
        vecs = [lam_phang_delta(d, khoa_float) for d in danh_sach_delta]
        so_chieu = vecs[0].shape[0]
        danh_sach_masked: List[np.ndarray] = [
            self._luong_tu_hoa(vec, w) for vec, w in zip(vecs, trong_so)
        ]
        chi_so_theo_id = {cid: idx for idx, cid in enumerate(client_ids)}

        # Sinh mặt nạ cho từng cặp (u, v) đúng một lần, cộng vào u và trừ khỏi v (mod 2^64)
        with np.errstate(over="ignore"):
            for i in range(so_client):
                u = sorted_ids[i]
                idx_u = chi_so_theo_id[u]
                for j in range(i + 1, so_client):
                    v = sorted_ids[j]
                    idx_v = chi_so_theo_id[v]
                    context = f"|r={vong_hoc}|g={ma_nhom}|u={u}|v={v}".encode("ascii")
                    seed = hashlib.sha256(bi_mat_phien[(u, v)] + context).digest()
                    mat_na = self._tao_mat_na(seed, so_chieu)

                    danh_sach_masked[idx_u] = danh_sach_masked[idx_u] + mat_na
                    danh_sach_masked[idx_v] = danh_sach_masked[idx_v] - mat_na
        thoi_gian_mask = time.perf_counter() - t_mask_start

        # --- Bước 3: Server chỉ cộng các vectơ đã che giấu, giải mã lượng tử ---
        t_agg_start = time.perf_counter()
        with np.errstate(over="ignore"):
            tong_u64 = np.zeros(so_chieu, dtype=np.uint64)
            for y_u in danh_sach_masked:
                tong_u64 = tong_u64 + y_u

        ket_qua_float = (
            tong_u64.view(np.int64).astype(np.float64) / (self.scale_factor * tong_w)
        ).astype(np.float32)
        delta_tong = phuc_hoi_delta(ket_qua_float, danh_sach_delta[0], khoa_float)
        thoi_gian_tong_hop = time.perf_counter() - t_agg_start

        # Đo byte thực tế client gửi lên (vectơ uint64 + 4 bytes int32 so_mau)
        byte_payload_len = sum(y.nbytes + 4 for y in danh_sach_masked)

        return delta_tong, {
            "byte_len": float(byte_dh_len + byte_payload_len),
            "byte_xuong": float(byte_dh_xuong),
            "thoi_gian_dh_s": thoi_gian_dh,
            "thoi_gian_mask_s": thoi_gian_mask,
            "thoi_gian_tong_hop_s": thoi_gian_tong_hop,
            "so_client_trong_nhom": float(so_client),
        }