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