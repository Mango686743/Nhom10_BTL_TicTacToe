# Ngân sách thực nghiệm – máy `bphnqnhnh`

- CPU: AMD64 Family 26 Model 96 Stepping 0, AuthenticAMD; 16 nhân logic; chạy song song 8 tiến trình
- Tốc độ MCTS (UCT, rollout ngẫu nhiên): 3x3 = 84,893 it/s; 9x9 = 11,330 it/s
- Số nước của một bên MCTS trong một ván 9x9 (MCTS vs MCTS): 9.5

| TN | Mô tả | Bàn | Triệu iteration | Giờ (1 tiến trình) |
|---|---|---|---|---|
| E0 | Bảng W,N,W/N ở gốc (3 seed x 100/1k/10k) | 3x3 | 0.0 | 0.00 |
| E0 | Như trên, 1 thế cờ 9x9 | 9x9 | 0.0 | 0.00 |
| E1 | Số nút Minimax/AB (không có MCTS) | - | 0.0 | 0.25 |
| E2a | MCTS 100/500/1000 it vs hoàn hảo + Random, 100 ván mỗi cặp | 3x3 | 1.4 | 0.00 |
| E2b | Vét cạn 4520 trạng thái x {10..500} x 5 seed | 3x3 | 19.9 | 0.07 |
| E3 | 4 c x {100..5000} x 50 ván vs MCTS chuẩn (1000 it) | 9x9 | 28.1 | 0.69 |
| E3 | Tỷ lệ chọn sai 3x3: 4 c x {100..5000} x 1 seed | 3x3 | 159.1 | 0.52 |
| E4 | Tỷ lệ chọn sai 3x3: 2 quy tắc x {10..200} | 3x3 | 3.4 | 0.01 |
| E4 | max-N vs max-W/N, {100,300,1000} x 100 ván | 9x9 | 2.7 | 0.07 |
| E5 | Rollout: cùng iteration {200,1000,3000} x 100 ván | 9x9 | 8.0 | 0.20 |
| E5 | Rollout: cùng thời gian 0.5 s và 1.0 s x 100 ván | 9x9 | 0.0 | 0.79 |
| E6 | Tinh chỉnh c: 4 biến thể x 7 c x {100,300} | 3x3 | 50.6 | 0.17 |
| E6 | Đường chọn sai 3x3: 4 biến thể x {10..500} | 3x3 | 15.9 | 0.05 |
| E6 | V2-V4 vs V1 ở 1000 it x 100 ván | 9x9 | 5.7 | 0.14 |
| E7 | Tinh chỉnh: 40 tổ hợp (c, lambda) x 20 ván ở 300 it | 9x9 | 4.6 | 0.11 |
| E7 | Ablation: 3 cấu hình vs UCT, {300,1000,3000} x 100 ván | 9x9 | 24.5 | 0.60 |
| E7 | Ablation 3x3: 2 cấu hình x {10..500} x 5 seed | 3x3 | 39.8 | 0.13 |
| E7 | Bộ chiến thuật 20 thế cờ x 4 cấu hình x {100..3000} x 5 seed | 9x9 | 1.8 | 0.04 |
| E7 | Cùng thời gian 1 s, 3 cấu hình x 100 ván | 9x9 | 0.0 | 1.58 |

**Tổng: 5.4 giờ trên 1 tiến trình ≈ 0.7 giờ khi chạy 8 tiến trình song song.**