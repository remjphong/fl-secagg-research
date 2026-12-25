import argparse
import copy
import csv
from datetime import datetime
import os
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from danh_gia.danh_gia_mo_hinh import tinh_muc_suy_giam
from du_lieu.chia_du_lieu import chia_du_lieu_cho_clients
from du_lieu.tai_du_lieu import tai_du_lieu
from loi_he_thong.server import ServerFL, chon_thiet_bi, tao_ham_mo_hinh
from phong_thu.fedavg import PhongThuFedAvg
from phong_thu.fedgt_defense import PhongThuFedGT
from phong_thu.phong_thu_nhom_cai_tien import PhongThuNhomCaiTien
from phong_thu.share_clustering import PhongThuSHARE
from tan_cong.backdoor_scaling import TanCongBackdoorScaling
from tan_cong.label_flipping import TanCongLabelFlipping
from tan_cong.sign_flipping import TanCongSignFlipping


def chon_client_doc_hai(so_client: int, ty_le_doc_hai: float, seed: int = 42) -> Set[int]:
    """Chọn cố định tập client độc hại theo tỷ lệ và seed (giữ công bằng giữa các phòng thủ)."""
    so_doc_hai = int(round(so_client * float(ty_le_doc_hai)))
    if so_doc_hai <= 0:
        return set()
    rng = np.random.default_rng(seed + 12345)
    chon = rng.choice(so_client, size=min(so_doc_hai, so_client), replace=False)
    return set(int(x) for x in chon.tolist())


def khoi_tao_tan_cong(
    loai_tan_cong: str,
    cau_hinh: dict,
    seed: int,
) -> Tuple[Optional[object], Optional[object]]:
    """Trả về (bo_tan_cong, ham_chen_trigger)."""
    loai = loai_tan_cong.strip().lower()
    cfg_atk = cau_hinh.get("tan_cong", {})
    ten_du_lieu = cau_hinh["du_lieu"]["ten"].strip().lower()
    so_lop = int(cau_hinh["mo_hinh"].get("so_lop", 10))

    if loai == "none":
        return None, None
    if loai == "label_flipping":
        atk = TanCongLabelFlipping(
            che_do="doi_xung",
            so_lop=so_lop,
            ty_le_mau_doc=1.0,
            seed=seed,
        )
        return atk, None
    if loai == "sign_flipping":
        he_so = float(cfg_atk.get("he_so_dao_dau", 10.0))
        atk = TanCongSignFlipping(he_so_dao_dau=he_so)
        return atk, None
    if loai == "backdoor_scaling":
        he_so = float(cfg_atk.get("he_so_scaling", 5.0))
        nhan_mt = int(cfg_atk.get("nhan_muc_tieu", 0))
        kich_thuoc_trig = 3 if ten_du_lieu == "mnist" else 4
        atk = TanCongBackdoorScaling(
            ten_du_lieu=ten_du_lieu,
            nhan_muc_tieu=nhan_mt,
            he_so_scaling=he_so,
            ty_le_mau_doc=0.3,
            kich_thuoc_trigger=kich_thuoc_trig,
            seed=seed,
        )
        return atk, atk.bo_chen_trigger
    raise ValueError(f"Kiểu tấn công không hợp lệ: '{loai_tan_cong}'.")


def khoi_tao_phong_thu(
    loai_phong_thu: str,
    cfg_fedgt: dict,
    ham_tao_mo_hinh,
    val_loader: DataLoader,
    device: torch.device,
    seed: int,
) -> object:
    loai = loai_phong_thu.strip().lower()
    if loai == "fedavg":
        return PhongThuFedAvg()
    if loai == "share":
        return PhongThuSHARE(
            kich_thuoc_cum=2,
            so_lan_phan_cum=1,
            thuat_toan_loc="trimmed_mean",
            ty_le_cat=0.2,
            seed=seed,
        )
    if loai == "fedgt":
        return PhongThuFedGT(
            cau_hinh_fedgt=cfg_fedgt,
            ham_tao_mo_hinh=ham_tao_mo_hinh,
            val_loader=val_loader,
            device=device,
        )
    if loai == "cai_tien":
        cfg_gt = cfg_fedgt.get("fedgt", cfg_fedgt)
        return PhongThuNhomCaiTien(
            ham_tao_mo_hinh=ham_tao_mo_hinh,
            val_loader=val_loader,
            device=device,
            che_do_kiem_thu="ket_hop",
            kich_thuoc_cum_g1=2,
            kich_thuoc_nhom_g2=2,
            nguong_sut_acc=float(cfg_gt.get("nguong_sut_acc", 3.0)),
            ty_le_tang_loss=float(cfg_gt.get("ty_le_tang_loss", 1.5)),
            ty_le_norm_toi_da=float(cfg_gt.get("ty_le_norm_toi_da", 1.6)),
            nguong_cosine=float(cfg_gt.get("nguong_cosine", 0.3)),
            seed=seed,
        )
    raise ValueError(f"Cơ chế phòng thủ không hợp lệ: '{loai_phong_thu}'.")


def luu_csv(duong_dan: str, cac_dong: List[Dict[str, object]]) -> None:
    if not cac_dong:
        return
    os.makedirs(os.path.dirname(duong_dan), exist_ok=True)
    cot = list(cac_dong[0].keys())
    with open(duong_dan, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cot)
        writer.writeheader()
        for dong in cac_dong:
            dong_ghi = {
                k: (str(v) if isinstance(v, (list, set, dict)) else v)
                for k, v in dong.items()
            }
            writer.writerow(dong_ghi)


def ve_bieu_do_so_sanh(
    lich_su_theo_kich_ban: Dict[str, List[Dict[str, object]]],
    thu_muc_luu: str,
    tien_to: str,
) -> None:
    """Vẽ biểu đồ Clean Accuracy và Uplink (MiB) theo vòng nếu đã cài matplotlib."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Ghi chú: Chưa cài matplotlib nên bỏ qua bước vẽ biểu đồ PNG (dữ liệu CSV đã lưu đủ).")
        return

    os.makedirs(thu_muc_luu, exist_ok=True)

    # 1. Biểu đồ Clean Accuracy
    plt.figure(figsize=(8, 4.8))
    for nhan, ls in lich_su_theo_kich_ban.items():
        vongs = [int(r["vong"]) for r in ls]
        accs = [float(r["clean_acc"]) for r in ls]
        plt.plot(vongs, accs, marker="o", linewidth=1.8, markersize=4, label=nhan)
    plt.xlabel("Vòng huấn luyện")
    plt.ylabel("Clean Accuracy (%)")
    plt.title(f"So sánh Clean Accuracy ({tien_to})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(thu_muc_luu, f"{tien_to}_clean_acc.png"), dpi=160)
    plt.close()

    # 2. Biểu đồ chi phí giao tiếp Uplink (MiB/vòng)
    plt.figure(figsize=(8, 4.8))
    for nhan, ls in lich_su_theo_kich_ban.items():
        vongs = [int(r["vong"]) for r in ls]
        ups = [float(r["giao_tiep_len_mib"]) for r in ls]
        plt.plot(vongs, ups, marker="s", linewidth=1.8, markersize=4, label=nhan)
    plt.xlabel("Vòng huấn luyện")
    plt.ylabel("Uplink (MiB / vòng)")
    plt.title(f"So sánh chi phí giao tiếp tải lên ({tien_to})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(thu_muc_luu, f"{tien_to}_uplink_mib.png"), dpi=160)
    plt.close()


def chay_mot_kich_ban(
    cau_hinh_goc: dict,
    cfg_fedgt: dict,
    tap_train,
    tap_test_sach,
    val_loader: DataLoader,
    chi_so_clients: Dict[int, List[int]],
    loai_tan_cong: str,
    loai_phong_thu: str,
    ty_le_doc_hai: float,
    so_vong: int,
    su_dung_secagg: bool,
    he_so_dao_dau: Optional[float] = None,
    he_so_scaling: Optional[float] = None,
    in_log: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    cfg = copy.deepcopy(cau_hinh_goc)
    seed = int(cfg["thuc_nghiem"].get("seed", 42))
    cfg["hoc_lien_ket"]["su_dung_secagg"] = bool(su_dung_secagg)
    if he_so_dao_dau is not None:
        cfg["tan_cong"]["he_so_dao_dau"] = float(he_so_dao_dau)
    if he_so_scaling is not None:
        cfg["tan_cong"]["he_so_scaling"] = float(he_so_scaling)

    so_client = int(cfg["hoc_lien_ket"]["so_client"])
    ds_doc_hai = (
        set()
        if loai_tan_cong == "none" or ty_le_doc_hai <= 0.0
        else chon_client_doc_hai(so_client, ty_le_doc_hai, seed=seed)
    )

    device = chon_thiet_bi(cfg["thuc_nghiem"].get("thiet_bi", "auto"))
    ham_mh = tao_ham_mo_hinh(cfg["mo_hinh"])
    bo_atk, ham_trig = khoi_tao_tan_cong(loai_tan_cong, cfg, seed=seed)
    co_che_pt = khoi_tao_phong_thu(loai_phong_thu, cfg_fedgt, ham_mh, val_loader, device, seed=seed)

    server = ServerFL(
        cau_hinh=cfg,
        tap_train=tap_train,
        tap_test=tap_test_sach,
        chi_so_clients=chi_so_clients,
        co_che_phong_thu=co_che_pt,
        danh_sach_doc_hai=ds_doc_hai,
        bo_tan_cong=bo_atk,
        ham_chen_trigger=ham_trig,
    )
    lich_su = server.huan_luyen(so_vong=so_vong, in_log=in_log)

    # Tổng hợp chỉ số định lượng cho báo cáo
    cuoi = lich_su[-1]
    clean_acc_cuoi = float(cuoi["clean_acc"])
    clean_acc_max = max(float(r["clean_acc"]) for r in lich_su)
    asr_cuoi = float(cuoi["asr"]) if cuoi["asr"] is not None else -1.0
    up_tb_mib = float(np.mean([float(r["giao_tiep_len_mib"]) for r in lich_su]))
    up_tong_mib = float(np.sum([float(r["giao_tiep_len_mib"]) for r in lich_su]))
    down_tb_mib = float(np.mean([float(r["giao_tiep_xuong_mib"]) for r in lich_su]))
    tg_tb_s = float(np.mean([float(r["thoi_gian_tong_ms"]) / 1000.0 for r in lich_su]))

    # Tính Precision / Recall phát hiện client độc hại trên các vòng có loại bỏ
    tp = fp = fn = 0
    for r in lich_su:
        loai = set(r["client_bi_loai"])  # type: ignore[arg-type]
        if not ds_doc_hai and not loai:
            continue
        tp += len(loai & ds_doc_hai)
        fp += len(loai - ds_doc_hai)
        # Chỉ tính FN dựa trên số độc hại thực tế tham gia vòng đó
        so_dh_vong = int(r["so_doc_hai_tham_gia"])
        fn += max(0, so_dh_vong - len(loai & ds_doc_hai))

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    tom_tat: Dict[str, object] = {
        "du_lieu": cfg["du_lieu"]["ten"],
        "phan_phoi": cfg["du_lieu"]["phan_phoi"],
        "tan_cong": loai_tan_cong,
        "ty_le_doc_hai": ty_le_doc_hai if loai_tan_cong != "none" else 0.0,
        "phong_thu": loai_phong_thu,
        "secagg": su_dung_secagg,
        "so_vong": so_vong,
        "clean_acc_cuoi": round(clean_acc_cuoi, 2),
        "clean_acc_max": round(clean_acc_max, 2),
        "suy_giam_acc": 0.0,  # sẽ cập nhật sau nếu có baseline sạch
        "asr_cuoi": round(asr_cuoi, 2) if asr_cuoi >= 0 else "N/A",
        "up_tb_mib": round(up_tb_mib, 2),
        "up_tong_mib": round(up_tong_mib, 2),
        "down_tb_mib": round(down_tb_mib, 2),
        "thoi_gian_tb_s": round(tg_tb_s, 2),
        "precision_loai": round(precision, 3),
        "recall_loai": round(recall, 3),
    }
    return lich_su, tom_tat


def phan_tich_tham_so() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy thực nghiệm FL + SecAgg + Tấn công đầu độc + Phòng thủ theo nhóm"
    )
    parser.add_argument("--config", type=str, default="cau_hinh/mnist_iid.yaml", help="Đường dẫn file YAML cấu hình")
    parser.add_argument("--config_fedgt", type=str, default="cau_hinh/ma_tran_fedgt.yaml", help="Đường dẫn cấu hình FedGT")
    parser.add_argument("--tan_cong", type=str, default="none", choices=["none", "label_flipping", "sign_flipping", "backdoor_scaling"])
    parser.add_argument("--phong_thu", type=str, default="fedavg", choices=["fedavg", "share", "fedgt", "cai_tien"])
    parser.add_argument("--ty_le_doc_hai", type=float, default=0.2, help="Tỷ lệ client độc hại (vd: 0.2)")
    parser.add_argument("--so_vong", type=int, default=None, help="Ghi đè số vòng huấn luyện")
    parser.add_argument("--khong_secagg", action="store_true", help="Tắt SecAgg để chạy Plain FedAvg đối chứng")
    parser.add_argument("--he_so_dao_dau", type=float, default=10.0, help="Hệ số k cho sign_flipping (-k*delta)")
    parser.add_argument("--he_so_scaling", type=float, default=5.0, help="Hệ số gamma cho backdoor_scaling")
    parser.add_argument("--chay_tat_ca", action="store_true", help="Chạy toàn bộ ma trận so sánh (3 tấn công x 4 phòng thủ + baseline sạch)")
    parser.add_argument("--thu_muc_ket_qua", type=str, default="ket_qua", help="Thư mục lưu CSV và biểu đồ")
    return parser.parse_args()


def main() -> None:
    args = phan_tich_tham_so()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_goc = yaml.safe_load(f)
    with open(args.config_fedgt, "r", encoding="utf-8") as f:
        cfg_fedgt = yaml.safe_load(f)

    seed = int(cfg_goc["thuc_nghiem"].get("seed", 42))
    so_vong = int(args.so_vong if args.so_vong is not None else cfg_goc["hoc_lien_ket"].get("so_vong", 10))
    su_dung_secagg = not args.khong_secagg

    tap_train, tap_test = tai_du_lieu(cfg_goc["du_lieu"]["ten"], cfg_goc["du_lieu"]["thu_muc"])
    chi_so_clients = chia_du_lieu_cho_clients(
        tap_train,
        cfg_goc["du_lieu"],
        int(cfg_goc["hoc_lien_ket"]["so_client"]),
        seed=seed,
    )

    # Tách tập validation sạch riêng cho server (không trùng tập test đánh giá)
    n_val = int(cfg_fedgt.get("fedgt", {}).get("so_mau_validation", 500))
    tap_val = Subset(tap_test, list(range(n_val)))
    tap_test_sach = Subset(tap_test, list(range(n_val, len(tap_test))))
    val_loader = DataLoader(tap_val, batch_size=128, shuffle=False)

    dau_tg = datetime.now().strftime("%Y%m%d_%H%M%S")
    ten_bo = f"{cfg_goc['du_lieu']['ten']}_{cfg_goc['du_lieu']['phan_phoi']}"

    if not args.chay_tat_ca:
        lich_su, tom_tat = chay_mot_kich_ban(
            cau_hinh_goc=cfg_goc,
            cfg_fedgt=cfg_fedgt,
            tap_train=tap_train,
            tap_test_sach=tap_test_sach,
            val_loader=val_loader,
            chi_so_clients=chi_so_clients,
            loai_tan_cong=args.tan_cong,
            loai_phong_thu=args.phong_thu,
            ty_le_doc_hai=args.ty_le_doc_hai,
            so_vong=so_vong,
            su_dung_secagg=su_dung_secagg,
            he_so_dao_dau=args.he_so_dao_dau,
            he_so_scaling=args.he_so_scaling,
            in_log=True,
        )
        ten_file = f"{ten_bo}_{args.tan_cong}_{args.phong_thu}_{dau_tg}"
        luu_csv(os.path.join(args.thu_muc_ket_qua, f"lich_su_{ten_file}.csv"), lich_su)
        luu_csv(os.path.join(args.thu_muc_ket_qua, f"tong_hop_{ten_file}.csv"), [tom_tat])
        print(f"\nĐã lưu kết quả vào thư mục '{args.thu_muc_ket_qua}/'.")
        return

    # Chế độ --chay_tat_ca: Chạy baseline sạch + 3 tấn công x 4 cơ chế phòng thủ
    bang_tong_hop: List[Dict[str, object]] = []
    print(f"=== CHẠY TOÀN BỘ MA TRẬN THỰC NGHIỆM: {ten_bo} | {so_vong} vòng | Độc hại: {args.ty_le_doc_hai*100:.0f}% ===")

    # 1. Baseline sạch để làm mốc tính suy giảm độ chính xác (Accuracy Drop)
    print("\n--- [Baseline Sạch] FedAvg + SecAgg (0% độc hại) ---")
    ls_sach, tt_sach = chay_mot_kich_ban(
        cfg_goc, cfg_fedgt, tap_train, tap_test_sach, val_loader, chi_so_clients,
        loai_tan_cong="none", loai_phong_thu="fedavg", ty_le_doc_hai=0.0,
        so_vong=so_vong, su_dung_secagg=su_dung_secagg, in_log=False,
    )
    clean_acc_moc = float(tt_sach["clean_acc_cuoi"])
    bang_tong_hop.append(tt_sach)
    luu_csv(os.path.join(args.thu_muc_ket_qua, f"lich_su_{ten_bo}_sach_{dau_tg}.csv"), ls_sach)
    print(f"  CleanAcc={clean_acc_moc:.2f}% | UpTB={tt_sach['up_tb_mib']} MiB | TgTB={tt_sach['thoi_gian_tb_s']}s")

    # 2. Quét 3 tấn công x 4 cơ chế phòng thủ
    ds_tan_cong = ["label_flipping", "sign_flipping", "backdoor_scaling"]
    ds_phong_thu = ["fedavg", "share", "fedgt", "cai_tien"]

    for atk in ds_tan_cong:
        print(f"\n================ Tấn công: {atk} ({args.ty_le_doc_hai*100:.0f}%) ================")
        lich_su_ve: Dict[str, List[Dict[str, object]]] = {"Sach (FedAvg)": ls_sach}
        for pt in ds_phong_thu:
            ls, tt = chay_mot_kich_ban(
                cfg_goc, cfg_fedgt, tap_train, tap_test_sach, val_loader, chi_so_clients,
                loai_tan_cong=atk, loai_phong_thu=pt, ty_le_doc_hai=args.ty_le_doc_hai,
                so_vong=so_vong, su_dung_secagg=su_dung_secagg,
                he_so_dao_dau=args.he_so_dao_dau, he_so_scaling=args.he_so_scaling,
                in_log=False,
            )
            tt["suy_giam_acc"] = round(tinh_muc_suy_giam(float(tt["clean_acc_cuoi"]), clean_acc_moc), 2)
            bang_tong_hop.append(tt)
            lich_su_ve[pt] = ls

            luu_csv(os.path.join(args.thu_muc_ket_qua, f"lich_su_{ten_bo}_{atk}_{pt}_{dau_tg}.csv"), ls)
            print(
                f"  {pt:<10} | CleanAcc={tt['clean_acc_cuoi']:6.2f}% (Drop={tt['suy_giam_acc']:+6.2f}%) "
                f"| ASR={str(tt['asr_cuoi']):>6} | UpTB={tt['up_tb_mib']:6.2f} MiB | UpTong={tt['up_tong_mib']:7.1f} MiB "
                f"| P={tt['precision_loai']:.2f} R={tt['recall_loai']:.2f}"
            )
        ve_bieu_do_so_sanh(lich_su_ve, args.thu_muc_ket_qua, f"{ten_bo}_{atk}_{dau_tg}")

    duong_dan_tong = os.path.join(args.thu_muc_ket_qua, f"tong_hop_{ten_bo}_{dau_tg}.csv")
    luu_csv(duong_dan_tong, bang_tong_hop)
    print(f"\nHoàn tất! Bảng tổng hợp đã lưu tại: {duong_dan_tong}")


if __name__ == "__main__":
    main()