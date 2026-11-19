# BTL AI – Tic-Tac-Toe (m,n,k): Minimax/Alpha–Beta và MCTS–UCT

Bài tập lớn giữa kỳ học phần Trí tuệ nhân tạo (UET). Trò chơi (m,n,k) tổng quát, thực nghiệm trên
(3,3,3) và (9,9,5). Thuật toán: Minimax, Alpha–Beta, MCTS–UCT (rollout ngẫu nhiên và heuristic).
Bonus: phân tích UCT, các biến thể công thức, cải tiến UCT-VP.

## Phạm vi
Không gồm cờ tướng và Bài 2.

## Cài đặt
```bash
# ===== Tạo env riêng (lộ trình yêu cầu Python >= 3.11) =====
conda create -n btl-ai python=3.11 -y
conda activate btl-ai

# ===== Cài thư viện + cài package tttai ở chế độ editable =====
cd ~/đường-dẫn/BTL_TTNT_TICTA...
pip install -r requirements.txt
pip install -e .

# ===== Kiểm tra =====
which python          # phải trỏ vào .../envs/btl-ai/bin/python
pytest; echo "exit code: $?"   # mong đợi: "no tests ran", exit code 5

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Chơi thử
```bash
python -m tttai.ui.cli
python -m tttai.ui.gui
```

## Chạy kiểm thử
```bash
pytest
```

## Chạy lại thí nghiệm
| Thí nghiệm | Lệnh | Thời gian dự kiến |
|---|---|---|
| E0–E7 | `bash experiments/run_all.sh` | TODO |

## Sinh lại bảng và hình
```bash
python analysis/make_tables.py
python analysis/make_figures.py
```

## Cấu trúc thư mục
TODO (dán cây thư mục cuối cùng)

## Phiên bản dùng để sinh số liệu
TODO (nhãn git, vd v0.2-experiments)
