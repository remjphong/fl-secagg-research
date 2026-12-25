from typing import Dict, List
import numpy as np


def _lay_mang_nhan(dataset) -> np.ndarray:
    """Trích xuất mảng nhãn numpy từ tập dữ liệu PyTorch (hỗ trợ cả Tensor và list)."""
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if hasattr(targets, "numpy"):
            return targets.numpy()
        return np.array(targets)
    return np.array([dataset[i][1] for i in range(len(dataset))])


def chia_iid(dataset, so_client: int, seed: int = 42) -> Dict[int, List[int]]:
    """Chia đều ngẫu nhiên toàn bộ tập dữ liệu cho các client (phân phối IID)."""
    rng = np.random.default_rng(seed)
    tat_ca_chi_so = np.arange(len(dataset))
    rng.shuffle(tat_ca_chi_so)

    cac_phan = np.array_split(tat_ca_chi_so, so_client)
    return {cid: phan.tolist() for cid, phan in enumerate(cac_phan)}


def chia_non_iid_dirichlet(
    dataset,
    so_client: int,
    alpha: float = 0.5,
    so_mau_toi_thieu: int = 10,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """
    Chia dữ liệu Non-IID theo phân phối Dirichlet(alpha).
    alpha càng nhỏ (vd: 0.1) thì mức độ lệch nhãn giữa các client càng lớn.
    """
    if alpha <= 0:
        raise ValueError("Tham số alpha của phân phối Dirichlet phải > 0.")

    rng = np.random.default_rng(seed)
    nhan = _lay_mang_nhan(dataset)
    cac_lop = np.unique(nhan)

    for _ in range(100):
        chi_so_clients: List[List[int]] = [[] for _ in range(so_client)]

        for lop in cac_lop:
            vi_tri_lop = np.where(nhan == lop)[0]
            rng.shuffle(vi_tri_lop)

            ty_le = rng.dirichlet(np.repeat(alpha, so_client))
            # Cân bằng để tránh một client ôm quá nhiều dữ liệu vượt mức trung bình quá xa
            ty_le = np.array([
                p * (len(idx_c) < len(dataset) / so_client)
                for p, idx_c in zip(ty_le, chi_so_clients)
            ])
            if ty_le.sum() == 0:
                ty_le = rng.dirichlet(np.repeat(alpha, so_client))
            else:
                ty_le = ty_le / ty_le.sum()

            diem_cat = (np.cumsum(ty_le) * len(vi_tri_lop)).astype(int)[:-1]
            cac_nhanh = np.split(vi_tri_lop, diem_cat)
            for cid, nhanh in enumerate(cac_nhanh):
                chi_so_clients[cid].extend(nhanh.tolist())

        kich_thuoc_nho_nhat = min(len(c) for c in chi_so_clients)
        if kich_thuoc_nho_nhat >= so_mau_toi_thieu:
            for cid in range(so_client):
                rng.shuffle(chi_so_clients[cid])
            return {cid: chi_so_clients[cid] for cid in range(so_client)}

    raise RuntimeError(
        f"Không thể chia Dirichlet sau 100 lần thử với alpha={alpha}, "
        f"so_client={so_client}, so_mau_toi_thieu={so_mau_toi_thieu}."
    )


def chia_non_iid_theo_lop(
    dataset,
    so_client: int,
    so_lop_moi_client: int = 2,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """
    Chia Pathological Non-IID (theo McMahan et al., 2017):
    Sắp xếp dữ liệu theo nhãn, cắt thành các mảnh (shards), mỗi client nhận đúng
    `so_lop_moi_client` mảnh.
    """
    rng = np.random.default_rng(seed)
    nhan = _lay_mang_nhan(dataset)

    tong_so_manh = so_client * so_lop_moi_client
    kich_thuoc_manh = len(dataset) // tong_so_manh
    if kich_thuoc_manh == 0:
        raise ValueError("Số mảnh vượt quá số lượng mẫu của tập dữ liệu.")

    thu_tu_theo_nhan = np.argsort(nhan)
    # Cắt phần dư nhỏ (nếu không chia hết) để các mảnh có kích thước đều nhau
    thu_tu_theo_nhan = thu_tu_theo_nhan[: tong_so_manh * kich_thuoc_manh]

    danh_sach_manh = [
        thu_tu_theo_nhan[i * kich_thuoc_manh : (i + 1) * kich_thuoc_manh]
        for i in range(tong_so_manh)
    ]
    thu_tu_manh = rng.permutation(tong_so_manh)

    chi_so_clients: Dict[int, List[int]] = {}
    for cid in range(so_client):
        manh_duoc_chon = thu_tu_manh[cid * so_lop_moi_client : (cid + 1) * so_lop_moi_client]
        ghep = np.concatenate([danh_sach_manh[m] for m in manh_duoc_chon])
        rng.shuffle(ghep)
        chi_so_clients[cid] = ghep.tolist()

    return chi_so_clients


def chia_du_lieu_cho_clients(dataset, cau_hinh_du_lieu: dict, so_client: int, seed: int = 42) -> Dict[int, List[int]]:
    """Hàm điều phối gọi đúng chiến lược chia dữ liệu theo file YAML."""
    phan_phoi = cau_hinh_du_lieu.get("phan_phoi", "iid").strip().lower()

    if phan_phoi == "iid":
        return chia_iid(dataset, so_client=so_client, seed=seed)
    if phan_phoi == "dirichlet":
        return chia_non_iid_dirichlet(
            dataset,
            so_client=so_client,
            alpha=float(cau_hinh_du_lieu.get("dirichlet_alpha", 0.5)),
            so_mau_toi_thieu=int(cau_hinh_du_lieu.get("so_mau_toi_thieu", 10)),
            seed=seed,
        )
    if phan_phoi == "theo_lop":
        return chia_non_iid_theo_lop(
            dataset,
            so_client=so_client,
            so_lop_moi_client=int(cau_hinh_du_lieu.get("so_lop_moi_client", 2)),
            seed=seed,
        )
    raise ValueError(f"Kiểu phân phối không hợp lệ: '{phan_phoi}'.")


def thong_ke_phan_bo(dataset, chi_so_clients: Dict[int, List[int]], so_client_hien_thi: int = 5) -> None:
    """In thống kê phân bố số lượng mẫu theo từng lớp của vài client đầu để kiểm chứng."""
    nhan = _lay_mang_nhan(dataset)
    so_lop = len(np.unique(nhan))

    print(f"Tổng số client: {len(chi_so_clients)} | Tổng mẫu đã chia: {sum(len(v) for v in chi_so_clients.values())}")
    for cid in range(min(so_client_hien_thi, len(chi_so_clients))):
        nhan_c = nhan[chi_so_clients[cid]]
        dem = np.bincount(nhan_c, minlength=so_lop)
        print(f"  Client {cid:2d} (tổng {len(nhan_c):4d}): {dem.tolist()}")