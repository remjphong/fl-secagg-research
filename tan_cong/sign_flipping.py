from typing import Dict, Optional
import torch


class TanCongSignFlipping:
    """
    Tấn công đầu độc cập nhật mô hình bằng đảo dấu (Untargeted Model Poisoning):
    Sau khi huấn luyện cục bộ để lấy delta = w_local - w_global, client độc hại
    gửi về delta_poison = -he_so_dao_dau * delta.
    """

    ten: str = "sign_flipping"

    def __init__(self, he_so_dao_dau: float = 1.0, bo_qua_bn_buffers: bool = True) -> None:
        if he_so_dao_dau <= 0:
            raise ValueError("he_so_dao_dau phải > 0.")
        self.he_so_dao_dau = float(he_so_dao_dau)
        self.bo_qua_bn_buffers = bool(bo_qua_bn_buffers)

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
                ket_qua[k] = -self.he_so_dao_dau * v
        return ket_qua