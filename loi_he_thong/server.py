import random
from typing import Callable, Dict, List, Optional, Set
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from danh_gia.danh_gia_mo_hinh import danh_gia_asr, danh_gia_clean_accuracy
from danh_gia.do_chi_phi import BoDoChiPhi
from loi_he_thong.client import ClientFL
from loi_he_thong.secagg import (
    GiaoThucSecAgg,
    ap_dung_delta,
    kich_thuoc_state_bytes,
    lay_khoa_float,
)
from mo_hinh.cnn_mnist import CNNMnist
from mo_hinh.resnet_cifar import tao_resnet20
from phong_thu.fedavg import PhongThuFedAvg


def dat_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def chon_thiet_bi(thiet_bi_cfg: str = "auto") -> torch.device:
    yeu_cau = thiet_bi_cfg.strip().lower()
    if yeu_cau == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(yeu_cau)


def tao_ham_mo_hinh(cau_hinh_mo_hinh: dict) -> Callable[[], nn.Module]:
    ten = cau_hinh_mo_hinh["ten"].strip().lower()
    so_lop = int(cau_hinh_mo_hinh.get("so_lop", 10))
    if ten == "cnn_mnist":
        return lambda: CNNMnist(so_lop=so_lop)
    if ten == "resnet20":
        return lambda: tao_resnet20(so_lop=so_lop)
    raise ValueError(f"Chưa hỗ trợ kiến trúc mô hình: '{ten}'.")


class ServerFL:
    """Bộ điều phối trung tâm của hệ thống Học liên kết."""

    def __init__(
        self,
        cau_hinh: dict,
        tap_train: Dataset,
        tap_test: Dataset,
        chi_so_clients: Dict[int, List[int]],
        co_che_phong_thu: Optional[object] = None,
        danh_sach_doc_hai: Optional[Set[int]] = None,
        bo_tan_cong: Optional[object] = None,
        ham_chen_trigger: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        tai_tao_khoa_dh_moi_vong: bool = False,
        dung_xof_shake256: bool = True,
        batch_size_test: int = 128,
    ) -> None:
        self.cau_hinh = cau_hinh
        self.cau_hinh_fl = cau_hinh["hoc_lien_ket"]
        self.seed = int(cau_hinh["thuc_nghiem"].get("seed", 42))
        dat_seed(self.seed)

        self.device = chon_thiet_bi(cau_hinh["thuc_nghiem"].get("thiet_bi", "auto"))
        self.ham_tao_mo_hinh = tao_ham_mo_hinh(cau_hinh["mo_hinh"])
        self.mo_hinh_toan_cuc = self.ham_tao_mo_hinh().to(self.device)
        self.khoa_float = lay_khoa_float(self.mo_hinh_toan_cuc.state_dict())

        self.test_loader = DataLoader(tap_test, batch_size=batch_size_test, shuffle=False)
        self.co_che_phong_thu = co_che_phong_thu if co_che_phong_thu is not None else PhongThuFedAvg()

        self.su_dung_secagg = bool(self.cau_hinh_fl.get("su_dung_secagg", True))
        self.secagg: Optional[GiaoThucSecAgg] = (
            GiaoThucSecAgg(
                tai_tao_khoa_moi_vong=tai_tao_khoa_dh_moi_vong,
                dung_xof_shake256=dung_xof_shake256,
            )
            if self.su_dung_secagg
            else None
        )

        self.danh_sach_doc_hai = set(danh_sach_doc_hai) if danh_sach_doc_hai else set()
        self.bo_tan_cong = bo_tan_cong
        self.ham_chen_trigger = ham_chen_trigger
        self.nhan_muc_tieu = int(cau_hinh.get("tan_cong", {}).get("nhan_muc_tieu", 0))

        self.clients: Dict[int, ClientFL] = {
            cid: ClientFL(
                client_id=cid,
                tap_du_lieu_goc=tap_train,
                chi_so_mau=indices,
                la_doc_hai=(cid in self.danh_sach_doc_hai),
                bo_tan_cong=self.bo_tan_cong if (cid in self.danh_sach_doc_hai) else None,
            )
            for cid, indices in chi_so_clients.items()
        }
        self.bo_do_chi_phi = BoDoChiPhi()

    def _chon_clients(self, vong_hoc: int) -> List[int]:
        tat_ca = sorted(self.clients.keys())
        k = int(self.cau_hinh_fl.get("client_moi_vong", len(tat_ca)))
        k = min(k, len(tat_ca))
        rng = np.random.default_rng(self.seed + vong_hoc * 1009)
        return sorted(rng.choice(tat_ca, size=k, replace=False).tolist())

    def lay_global_state_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.mo_hinh_toan_cuc.state_dict().items()}

    def chay_mot_vong(self, vong_hoc: int) -> Dict[str, object]:
        self.bo_do_chi_phi.bat_dau_vong(vong_hoc)

        global_state = self.lay_global_state_cpu()
        selected_ids = self._chon_clients(vong_hoc)

        # Chi phí gửi mô hình toàn cục xuống các client được chọn
        byte_mo_hinh = kich_thuoc_state_bytes(global_state)
        self.bo_do_chi_phi.ghi_nhan_giao_tiep(byte_xuong=len(selected_ids) * byte_mo_hinh)

        danh_sach_delta: List[Dict[str, torch.Tensor]] = []
        danh_sach_so_mau: List[int] = []
        danh_sach_int_buf: List[Dict[str, torch.Tensor]] = []
        losses_client: List[float] = []

        for cid in selected_ids:
            delta, meta_client = self.clients[cid].huan_luyen_cuc_bo(
                global_state=global_state,
                ham_tao_mo_hinh=self.ham_tao_mo_hinh,
                khoa_float=self.khoa_float,
                cau_hinh_fl=self.cau_hinh_fl,
                device=self.device,
                vong_hoc=vong_hoc,
            )
            danh_sach_delta.append(delta)
            danh_sach_so_mau.append(int(meta_client["so_mau"]))
            if meta_client["int_buffers"]:
                danh_sach_int_buf.append(meta_client["int_buffers"])  # type: ignore[arg-type]
            losses_client.append(float(meta_client["loss_tb"]))
            self.bo_do_chi_phi.ghi_nhan_thoi_gian(
                "thoi_gian_train_ms", float(meta_client["thoi_gian_train_s"])
            )

        # Tổng hợp cập nhật qua cơ chế phòng thủ (kèm SecAgg hộp đen nếu bật)
        tham_so_tong_hop = dict(
            client_ids=selected_ids,
            danh_sach_delta=danh_sach_delta,
            danh_sach_so_mau=danh_sach_so_mau,
            khoa_float=self.khoa_float,
            vong_hoc=vong_hoc,
            secagg=self.secagg,
            dung_trong_so_mau=True,
        )
        if getattr(self.co_che_phong_thu, "can_global_state", False):
            tham_so_tong_hop["global_state"] = global_state
        delta_toan_cuc, meta_agg = self.co_che_phong_thu.tong_hop(**tham_so_tong_hop)  # type: ignore[attr-defined]

        self.bo_do_chi_phi.ghi_nhan_giao_tiep(
            byte_len=int(meta_agg.get("byte_len", 0)),
            byte_xuong=int(meta_agg.get("byte_xuong", 0)),
        )
        self.bo_do_chi_phi.ghi_nhan_thoi_gian(
            "thoi_gian_secagg_dh_ms", float(meta_agg.get("thoi_gian_dh_s", 0.0))
        )
        self.bo_do_chi_phi.ghi_nhan_thoi_gian(
            "thoi_gian_secagg_mask_ms", float(meta_agg.get("thoi_gian_mask_s", 0.0))
        )
        self.bo_do_chi_phi.ghi_nhan_thoi_gian(
            "thoi_gian_phong_thu_ms",
            float(meta_agg.get("thoi_gian_phong_thu_s", 0.0))
            + float(meta_agg.get("thoi_gian_tong_hop_s", 0.0)),
        )

        state_moi = ap_dung_delta(
            global_state=global_state,
            delta_dict=delta_toan_cuc,
            lr_server=1.0,
            int_buffers_clients=danh_sach_int_buf if danh_sach_int_buf else None,
        )
        self.mo_hinh_toan_cuc.load_state_dict(state_moi)

        with self.bo_do_chi_phi.do_thoi_gian("thoi_gian_danh_gia_ms"):
            kq_clean = danh_gia_clean_accuracy(self.mo_hinh_toan_cuc, self.test_loader, self.device)
            kq_asr = (
                danh_gia_asr(
                    self.mo_hinh_toan_cuc,
                    self.test_loader,
                    self.device,
                    self.ham_chen_trigger,
                    self.nhan_muc_tieu,
                )
                if self.ham_chen_trigger is not None
                else None
            )

        chi_phi = self.bo_do_chi_phi.ket_thuc_vong()
        so_doc_hai_tham_gia = sum(1 for cid in selected_ids if cid in self.danh_sach_doc_hai)

        ban_ghi: Dict[str, object] = {
            "vong": vong_hoc,
            "clean_acc": kq_clean["clean_acc"],
            "clean_loss": kq_clean["clean_loss"],
            "train_loss_tb": float(np.mean(losses_client)) if losses_client else 0.0,
            "asr": kq_asr["asr"] if kq_asr is not None else None,
            "so_doc_hai_tham_gia": so_doc_hai_tham_gia,
            "client_bi_loai": meta_agg.get("client_bi_loai", []),
            **chi_phi,
        }
        return ban_ghi

    def huan_luyen(self, so_vong: Optional[int] = None, in_log: bool = True) -> List[Dict[str, object]]:
        tong_vong = int(so_vong if so_vong is not None else self.cau_hinh_fl.get("so_vong", 10))
        lich_su: List[Dict[str, object]] = []

        if in_log:
            che_do = "FedAvg + SecAgg" if self.su_dung_secagg else "FedAvg (Plain)"
            print(
                f"Bắt đầu huấn luyện | Thiết bị: {self.device} | Chế độ: {che_do} | "
                f"Phòng thủ: {getattr(self.co_che_phong_thu, 'ten', 'custom')} | Số vòng: {tong_vong}"
            )
            print(
                f"{'Vòng':>4} | {'CleanAcc':>8} | {'Loss':>7} | {'Up(MiB)':>8} | "
                f"{'Down(MiB)':>9} | {'DH(ms)':>8} | {'Mask(ms)':>8} | {'Tổng(s)':>7}"
            )
            print("-" * 80)

        for vong in range(1, tong_vong + 1):
            kq = self.chay_mot_vong(vong)
            lich_su.append(kq)
            if in_log:
                print(
                    f"{vong:4d} | {kq['clean_acc']:7.2f}% | {kq['clean_loss']:7.4f} | "
                    f"{kq['giao_tiep_len_mib']:8.2f} | {kq['giao_tiep_xuong_mib']:9.2f} | "
                    f"{kq['thoi_gian_secagg_dh_ms']:8.1f} | {kq['thoi_gian_secagg_mask_ms']:8.1f} | "
                    f"{kq['thoi_gian_tong_ms'] / 1000.0:7.2f}"
                )
        return lich_su