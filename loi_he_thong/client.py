import time
from typing import Callable, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from loi_he_thong.secagg import tinh_delta_state


class ClientFL:
    """Đại diện cho một client tham gia Federated Learning."""

    def __init__(
        self,
        client_id: int,
        tap_du_lieu_goc: Dataset,
        chi_so_mau: List[int],
        la_doc_hai: bool = False,
        bo_tan_cong: Optional[object] = None,
    ) -> None:
        self.client_id = client_id
        self.tap_du_lieu_goc = tap_du_lieu_goc
        self.chi_so_mau = list(chi_so_mau)
        self.so_mau = len(self.chi_so_mau)
        self.la_doc_hai = la_doc_hai
        self.bo_tan_cong = bo_tan_cong

    def _tao_dataloader(self, batch_size: int) -> DataLoader:
        tap_con: Dataset = Subset(self.tap_du_lieu_goc, self.chi_so_mau)
        # Hook cho tấn công dữ liệu (Label-Flipping / Backdoor data) ở Chặng 3
        if self.la_doc_hai and self.bo_tan_cong is not None and hasattr(self.bo_tan_cong, "dau_doc_du_lieu"):
            tap_con = self.bo_tan_cong.dau_doc_du_lieu(tap_con)

        # Tránh batch cuối có đúng 1 mẫu gây lỗi BatchNorm2d của ResNet-20
        bo_batch_cuoi = len(tap_con) > batch_size and (len(tap_con) % batch_size == 1)
        return DataLoader(
            tap_con,
            batch_size=batch_size,
            shuffle=True,
            drop_last=bo_batch_cuoi,
        )

    def huan_luyen_cuc_bo(
        self,
        global_state: Dict[str, torch.Tensor],
        ham_tao_mo_hinh: Callable[[], nn.Module],
        khoa_float: List[str],
        cau_hinh_fl: dict,
        device: torch.device,
        vong_hoc: int = 0,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
        """Huấn luyện cục bộ từ global_state và trả về (delta_state, thong_tin_huan_luyen)."""
        t0 = time.perf_counter()

        model = ham_tao_mo_hinh().to(device)
        model.load_state_dict(global_state)
        model.train()

        local_epochs = int(cau_hinh_fl.get("local_epochs", 1))
        batch_size = int(cau_hinh_fl.get("batch_size", 32))
        lr = float(cau_hinh_fl.get("lr", 0.01))
        momentum = float(cau_hinh_fl.get("momentum", 0.9))
        weight_decay = float(cau_hinh_fl.get("weight_decay", 0.0))

        loader = self._tao_dataloader(batch_size)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        tong_loss = 0.0
        tong_mau_da_hoc = 0

        for _ in range(local_epochs):
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                tong_loss += float(loss.item()) * int(y.size(0))
                tong_mau_da_hoc += int(y.size(0))

        local_state = model.state_dict()
        delta = tinh_delta_state(local_state, global_state, khoa_float)

        # Hook cho tấn công cập nhật mô hình (Sign-Flipping / Scaling) ở Chặng 3
        if self.la_doc_hai and self.bo_tan_cong is not None and hasattr(self.bo_tan_cong, "dau_doc_cap_nhat"):
            delta = self.bo_tan_cong.dau_doc_cap_nhat(
                delta=delta,
                global_state=global_state,
                vong_hoc=vong_hoc,
            )

        int_buffers = {
            k: v.detach().cpu().clone()
            for k, v in local_state.items()
            if not torch.is_floating_point(v)
        }
        loss_tb = tong_loss / tong_mau_da_hoc if tong_mau_da_hoc > 0 else 0.0

        return delta, {
            "client_id": self.client_id,
            "so_mau": self.so_mau,
            "loss_tb": loss_tb,
            "thoi_gian_train_s": time.perf_counter() - t0,
            "int_buffers": int_buffers,
            "la_doc_hai": self.la_doc_hai,
        }