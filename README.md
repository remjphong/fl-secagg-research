# Federated Learning & Secure Aggregation Research

**Research Topic:** Nghiên cứu cơ chế chống tấn công đầu độc mô hình tương thích với Secure Aggregation trong Federated Learning.

**Current Status:** Week 3 — Secure Aggregation & Experimental Baseline

## Project Overview

Dự án nghiên cứu tác động của model poisoning trong Federated Learning và hướng xây dựng cơ chế phòng thủ tương thích với Secure Aggregation (SecAgg).

Hệ thống hiện tại sử dụng Python để mô phỏng Federated Learning với thuật toán FedAvg, nhằm chuẩn bị môi trường thực nghiệm cho các giai đoạn nghiên cứu tiếp theo.

## Week 3 — Current Progress

- Xây dựng FedAvg baseline với 10 client logic.
- Triển khai Softmax Regression trên bộ dữ liệu Digits.
- Phân chia dữ liệu IID, hỗ trợ local training và weighted aggregation.
- Mô phỏng sign-flipping với 20% client độc hại.
- Chạy 10 communication rounds và lưu kết quả Accuracy.
- Kiểm chứng nguyên lý pairwise masking và tính tương đương với FedAvg.
- Kiểm thử mô phỏng dropout recovery: 3/3 tests PASS.

**Lưu ý:** Secure Aggregation hiện chỉ được mô phỏng ở mức toán học, chưa triển khai giao thức mật mã bảo mật thực tế.

## Project Structure

```text
fl-secagg-research/
├── main.py
├── data.py
├── model.py
├── client.py
├── server.py
├── attacks.py
├── secagg_demo.py
├── tests/
├── results/
├── docs/
│   └── report_w3.txt
├── requirements.txt
└── README.md
```

## Running the Project

Yêu cầu Python 3 và môi trường Linux/WSL2.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Chạy FedAvg baseline:

```bash
python main.py --attack none --seed 42
```

Chạy sign-flipping với 20% client độc hại:

```bash
python main.py --attack sign-flipping --malicious-ratio 0.2 --seed 42
```

Kiểm tra masking và dropout:

```bash
python secagg_demo.py
python -m pytest -v tests/test_dropout_demo.py
```

## Week 4 — Next Steps

1. Hoàn thiện và mở rộng kiểm thử FedAvg baseline.
2. Triển khai phân phối dữ liệu non-IID.
3. Bổ sung label-flipping attack.
4. Chạy thí nghiệm với nhiều tỷ lệ client độc hại và random seeds.
5. Nghiên cứu hướng tích hợp giao thức Secure Aggregation thực tế.
6. Bổ sung metrics và phân tích kết quả thực nghiệm.

## Research Progress

Báo cáo chi tiết tiến độ tuần 3: `docs/report_w3.txt`.

**Research period:** October 2026 – March 2027.