# Các quyết định thiết kế thực nghiệm

## D1 – Đối thủ cố định cho E3 trên 9x9 (cập nhật 28/11/2026, A)
- Chọn: MCTS chuẩn = MCTSAgent(UCT(c=1.4), RandomRollout(), MaxN(), iterations=1000).
- Thay cho lựa chọn ban đầu AB-d2 (25/11), vì chạy thử (results/k20_pilot_e3.txt):
  - MCTS 1000/5000 it vs AB-d2: 0/6 ván; vs AB-d1: 0/6 -> hiệu ứng sàn.
  - MCTS 100/1000 it vs RandomNear: 0.90 / 1.00 -> hiệu ứng trần.
  - vs MCTS chuẩn: 200 it 0.10; c=0.5 0.50; 5000 it 1.00 -> phân biệt rõ.
- AB-d2 vẫn dùng: dòng "MCTS vs Alpha-Beta" (Bảng II) và so sánh rollout (E5).

## D2 – Ngân sách và phân máy (28/11/2026, A+B)
- Ước lượng: docs/budget_<máy>.md (tự đo tốc độ trên từng máy).
- Tổng ~5-6 giờ/1 tiến trình; phần tốn nhất: các thí nghiệm "cùng thời gian" (E5, E7).
- Hệ số an toàn x1.5-2 cho E5, E7 (rollout heuristic, UCT-VP chậm hơn).
- Đo trên máy A (docs/budget_bphnqnhnh.md): AMD 16 nhân logic; 9x9 = 11,330 it/s;
  tổng ~5.4 giờ/1 tiến trình.
- Cả hai máy chạy TOÀN BỘ E0-E7 từ cùng nhãn git, cùng Python 3.11;
  ghi vào results/raw_A/ và results/raw_B/.
- Kiểm tra tái lập: thí nghiệm theo iteration phải trùng từng ván
  (trừ cột thời gian); thí nghiệm theo thời gian so sánh khoảng tin cậy.
- Báo cáo dùng số liệu máy A; máy B dùng để kiểm chứng.