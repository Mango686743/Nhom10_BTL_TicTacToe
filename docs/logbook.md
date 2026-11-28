# Nhật ký làm việc

Mỗi ngày: làm gì · gặp lỗi gì · sửa thế nào · số đo (nếu có).

## 2026-11-19 (B)
- Làm: tạo cây thư mục theo [LT 3.2], requirements.txt, .gitignore, pyproject.toml, README khung, Agent base.
- Lỗi / vướng:
- Ghi chú: cấu trúc cũ đã sao lưu ra ngoài repo (backup_old_structure_*.tar.gz).

# Các quyết định thiết kế thực nghiệm

## D1 – Đối thủ cố định cho E3 trên 9x9 (28/11/2026, A)
- Chọn: AlphaBetaAgent(depth=2, evaluate=evaluate, ordering="eval", radius=1).
- Căn cứ:
  - Tốc độ (results/k18_bench_depth.txt): ~0.007 s/nước ở độ sâu 2.
  - Thang sức mạnh (results/raw/k18_ladder.csv; chạy qua arena.play_match,
    20 ván/trận, random_open=True, đổi màu), tỷ lệ điểm [KTC Wilson 95%]:
    d1 vs Random 1.00 [0.84; 1.00]; d2 vs d1 0.95 [0.76; 0.99];
    d3 vs d2 0.17 [0.07; 0.39]; d3 vs d1 0.90 [0.70; 0.97];
    d4 vs d2 0.78 [0.56; 0.90].
  - Độ sâu lẻ thua độ sâu chẵn thấp hơn (hiệu ứng chẵn lẻ, có ý nghĩa
    thống kê) -> chỉ dùng độ sâu chẵn.
- Dự phòng: nếu chạy thử E3 (K24) cho thấy hiệu ứng trần -> depth=4
  (mạnh hơn d2 có ý nghĩa; ~0.22 s/nước).