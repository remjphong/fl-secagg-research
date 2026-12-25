from contextlib import contextmanager
import time
from typing import Dict, List


BYTES_PER_MIB = 1024.0 * 1024.0


class BoDoChiPhi:
    """Theo dõi chi phí tính toán (ms) và chi phí giao tiếp (bytes/MiB) theo từng vòng."""

    def __init__(self) -> None:
        self.lich_su: List[Dict[str, float]] = []
        self._vong_hien_tai: Dict[str, float] = {}
        self._thoi_diem_bat_dau: float = 0.0

    def bat_dau_vong(self, vong_hoc: int) -> None:
        self._thoi_diem_bat_dau = time.perf_counter()
        self._vong_hien_tai = {
            "vong": float(vong_hoc),
            "byte_len": 0.0,
            "byte_xuong": 0.0,
            "thoi_gian_train_ms": 0.0,
            "thoi_gian_secagg_dh_ms": 0.0,
            "thoi_gian_secagg_mask_ms": 0.0,
            "thoi_gian_phong_thu_ms": 0.0,
            "thoi_gian_danh_gia_ms": 0.0,
            "thoi_gian_tong_ms": 0.0,
        }

    def ghi_nhan_thoi_gian(self, khoa: str, so_giay: float) -> None:
        ms = float(so_giay) * 1000.0
        self._vong_hien_tai[khoa] = self._vong_hien_tai.get(khoa, 0.0) + ms

    def ghi_nhan_giao_tiep(self, byte_len: int = 0, byte_xuong: int = 0) -> None:
        self._vong_hien_tai["byte_len"] += float(byte_len)
        self._vong_hien_tai["byte_xuong"] += float(byte_xuong)

    @contextmanager
    def do_thoi_gian(self, khoa: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.ghi_nhan_thoi_gian(khoa, time.perf_counter() - t0)

    def ket_thuc_vong(self) -> Dict[str, float]:
        tong_giay = time.perf_counter() - self._thoi_diem_bat_dau
        self._vong_hien_tai["thoi_gian_tong_ms"] = tong_giay * 1000.0

        byte_len = self._vong_hien_tai["byte_len"]
        byte_xuong = self._vong_hien_tai["byte_xuong"]
        self._vong_hien_tai["giao_tiep_len_mib"] = byte_len / BYTES_PER_MIB
        self._vong_hien_tai["giao_tiep_xuong_mib"] = byte_xuong / BYTES_PER_MIB
        self._vong_hien_tai["giao_tiep_tong_mib"] = (byte_len + byte_xuong) / BYTES_PER_MIB

        ban_ghi = dict(self._vong_hien_tai)
        self.lich_su.append(ban_ghi)
        return ban_ghi

    def xuat_lich_su(self) -> List[Dict[str, float]]:
        return list(self.lich_su)