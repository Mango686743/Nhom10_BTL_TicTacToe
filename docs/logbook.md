# Nhật ký làm việc

Mỗi ngày: làm gì · gặp lỗi gì · sửa thế nào · số đo (nếu có).

## 2026-11-19 (B)
- Làm: tạo cây thư mục theo [LT 3.2], requirements.txt, .gitignore, pyproject.toml, README khung, Agent base.
- Lỗi / vướng:
- Ghi chú: cấu trúc cũ đã sao lưu ra ngoài repo (backup_old_structure_*.tar.gz).

## K19 đo tốc độ MCTS trên LAPTOP-EBKBEA98 của Vũ (x86_64, 20 nhân, Python 3.11.18):
  - 3x3: 65,164 it/s trung bình trong ván (MCTS 1000 it vs Random), 3.3 nước MCTS/ván
  - 5x5: 24,891 it/s trung bình trong ván (MCTS 1000 it vs Random), 7.4 nước MCTS/ván
  - 9x9: 11,222 it/s trung bình trong ván (MCTS 1000 it vs Random), 12.0 nước MCTS/ván

## 2026-11-30:
- Chạy K24, 25: Thí nghiệm E3 mất 4.9 phút : log git: 35d5869
- Tổng số ván: 1200 (mong đợi 24 x 50 = 1200)
c \ iter     100    200    500   1000   2000   5000
     0.5      0.06   0.20   0.54   0.82   0.84   0.92
     1.0      0.02   0.16   0.34   0.52   0.66   0.90
     1.4      0.04   0.08   0.24   0.46   0.78   0.92
     2.0      0.04   0.04   0.18   0.56   0.68   0.96

- Chạy K28,30,32: log git: df97c07
## 2026-11-30 (B) – K24, K25, K28, K30, K32, K33, K38, K39
- K24: rollout heuristic (thắng ngay -> chặn ngay -> lân cận bán kính 1, ε=0.1). Từ bàn 3x3 trống: hòa 48.4% (ngẫu nhiên: 12.7%).
  Tốc độ 9x9: khoảng 400–1 100 rollout/s, chậm hơn ngẫu nhiên khoảng 10–20 lần.
- K25 E3 (9x9, đối thủ MCTS c=1.4, 1000 it, 50 ván/ô): c=1.4 tại 1000 it được 0.46 (≈0.5 vì đấu chính nó -> kiểm tra đúng).
  c=0.5 mạnh nhất ở ngân sách trung bình (0.54 ở 500 it, 0.82 ở 1000 it); ở 5000 it mọi c đều khoảng 0.90–0.96.
- K28 E0: thế cờ của đề -> chọn ô 8 ở mọi mức; W/N ô 8: 0.74 (100 it) -> 0.61 (1000) -> 0.52 (10 000).
  Thế 9x9 bắt buộc chặn (ô 40): UCT rollout ngẫu nhiên bỏ lỡ ở 100 và 1000 it (0/3 seed), chọn đúng ở 10 000 it (3/3).
- K28 E4 (max-N vs max-W/N, 100 ván): 0.44 / 0.53 / 0.54 ở 100 / 300 / 1000 it -> chưa phân biệt được (CI khoảng ±0.1).
- K30 E5: cùng iteration heuristic 0.45 / 0.69 / 0.63 (200 / 1000 / 3000 it); cùng thời gian 0.05 (0.5 s) và 0.10 (1.0 s)
  vì heuristic chỉ khoảng 650–1 100 it/s so với 6 300–8 900 it/s. 3x3: heuristic giảm tỷ lệ chọn sai khoảng một nửa.
- K33 UCT-VP: 12 test đạt (λ=0 + phương sai tối đa trùng UCT gốc; ρ tính tay 0.815416; H dựng lại bàn theo đường đi).
- K39 E7 (100 ván/mức): UCT+P thắng UCT có ý nghĩa ở 300 it (0.66 [0.56, 0.75]) và 1000 it (0.61 [0.51, 0.70]), hết ở 3000 it (0.53).
  UCT+V ≈ UCT (0.48 / 0.51 / 0.48). UCT-VP giống hệt UCT+P (ρ luôn = 1 trên 9x9: cần N_i > 32·ln N_parent, vd > 221 khi N_parent = 1000,
  nhưng 73 nước chia 1000 lượt thăm). Cùng thời gian 1 s: UCT+V 0.40 (kém hơn rõ), UCT+P 0.59, UCT-VP 0.42 -> phần phương sai tốn thêm chi phí mà không có lợi.
- Nhận xét: tiên nghiệm chỉ có tác dụng sau khi mọi nước đã được thử 1 lần (nút chưa thăm = ∞), nên ở ngân sách rất nhỏ trên 9x9 chưa giúp được.
