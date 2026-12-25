from typing import Dict, List, Optional, Tuple
import torch

from loi_he_thong.secagg import GiaoThucSecAgg, tong_hop_khong_ma_hoa


class PhongThuFedAvg:
    """Baseline FedAvg tiêu chuẩn: không lọc bỏ client (có hoặc không kèm SecAgg)."""

    ten: str = "fedavg"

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
        if secagg is not None:
            delta_tong, thong_ke = secagg.tong_hop_an_toan(
                client_ids=client_ids,
                danh_sach_delta=danh_sach_delta,
                danh_sach_so_mau=danh_sach_so_mau,
                khoa_float=khoa_float,
                vong_hoc=vong_hoc,
                ma_nhom=0,
                dung_trong_so_mau=dung_trong_so_mau,
            )
        else:
            delta_tong, thong_ke = tong_hop_khong_ma_hoa(
                danh_sach_delta=danh_sach_delta,
                danh_sach_so_mau=danh_sach_so_mau,
                khoa_float=khoa_float,
                dung_trong_so_mau=dung_trong_so_mau,
            )

        ket_qua_meta: Dict[str, object] = dict(thong_ke)
        ket_qua_meta["thoi_gian_phong_thu_s"] = 0.0
        ket_qua_meta["client_bi_loai"] = []
        return delta_tong, ket_qua_meta