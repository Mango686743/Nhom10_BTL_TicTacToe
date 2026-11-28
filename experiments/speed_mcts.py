"""speed_mcts.py – K19: đo tốc độ MCTS (iteration/giây) trên máy đang chạy [LT 5.3].

Số đo dùng cho:
  (1) công thức ngân sách [LT 5.3]: T ≈ #ván × #nước MCTS mỗi ván × #iteration mỗi nước / tốc độ  (K20);
  (2) mục V. Experimental Setup của báo cáo (phần cứng, phần mềm, tốc độ).
Chạy ở gốc repo:  python experiments/speed_mcts.py        (khoảng 20 giây đến vài phút tùy máy)
Kết quả: in bảng ra màn hình + ghi results/raw/speed_mcts.csv (mỗi lần đo một dòng).
Mỗi máy chạy thí nghiệm qua đêm đều nên chạy script này một lần (tốc độ khác nhau giữa các máy).
"""
import csv
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.random_agent import RandomAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import play_game, random_opening
from tttai.game.mnk import MNKState

OUT_CSV = Path("results/raw/speed_mcts.csv")
SEEDS = [0, 1, 2]                 # lặp 3 lần mỗi phép đo, lấy trung vị (bớt nhiễu do máy bận việc khác)
ITERS = [100, 1000, 5000]         # 3 mức trong lưới E3 [LT 5.3]: tốc độ có thể đổi khi cây sâu hơn
# Các bàn đo: (m, n, k, tên). 3x3 và 9x9 theo LT 6.1; 5x5 (k=5) vì đề cập nhật bàn nhỏ nhất 5x5.
BOARDS = [(3, 3, 3, "3x3"), (5, 5, 5, "5x5"), (9, 9, 5, "9x9")]


def make_mcts(iters, seed):
    return MCTSAgent(UCT(math.sqrt(2)), RandomRollout(), MaxN(), iterations=iters, seed=seed)


def state_from(m, n, k, moves):
    s = MNKState(m, n, k)
    for mv in moves:
        s.play(mv)
    return s


def iters_per_sec(state, iters, seed):
    """Chạy MCTS một nước tại `state`, trả về iteration/giây (thời gian lấy từ last_stats)."""
    agent = make_mcts(iters, seed)
    agent.select_move(state)
    st = agent.last_stats()
    return st["nodes"] / st["time"]


# ===================== 0. THÔNG TIN MÁY (ghi vào mục Experimental Setup) =====================
print("=" * 20, "0. THÔNG TIN MÁY", "=" * 20)
machine = {
    "machine": platform.node(),
    "cpu": platform.processor() or platform.machine(),
    "cores": os.cpu_count(),
    "os": f"{platform.system()} {platform.release()}",
    "python": platform.python_version(),
}
for key, val in machine.items():
    print(f"  {key:8s}: {val}")

rows = []    # các dòng ghi CSV

# ===================== 1. TỐC ĐỘ TẠI GỐC CÁC THẾ CỜ CỐ ĐỊNH =====================
# Bàn trống: đầu ván, nhiều ô trống nhất -> rollout dài nhất -> chậm nhất.
# 9x9 sau khai cuộc cân bằng [LT 6.1]: đúng điểm xuất phát của các ván thí nghiệm 9x9.
print("\n" + "=" * 20, "1. TỐC ĐỘ TẠI GỐC (trung vị 3 seed)", "=" * 20)
positions = []
for m, n, k, name in BOARDS:
    positions.append((f"{name} bàn trống", m, n, k, []))
positions.insert(1, ("3x3 thế cờ của đề", 3, 3, 3, [1, 0, 6, 4]))
positions.append(("9x9 sau khai cuộc", 9, 9, 5, random_opening(9, 9, random.Random("opening-0"))))

print(f"  {'thế cờ':22s}" + "".join(f"{it:>12d} it" for it in ITERS))
for label, m, n, k, moves in positions:
    line = f"  {label:22s}"
    for it in ITERS:
        speeds = [iters_per_sec(state_from(m, n, k, moves), it, sd) for sd in SEEDS]
        med = statistics.median(speeds)
        line += f"{med:12,.0f}/s"
        rows.append({"kind": "root", "position": label, "m": m, "n": n, "k": k, "iters": it,
                     "iters_per_sec": round(med, 1), "mcts_moves_per_game": "", **machine})
    print(line)

# ===================== 2. TỐC ĐỘ TRUNG BÌNH TRONG VÁN THẬT =====================
# Trong ván thật, càng về cuối càng ít ô trống -> rollout ngắn -> nhanh hơn bàn trống.
# Công thức [LT 5.3] cần tốc độ TRUNG BÌNH cả ván và số nước MCTS mỗi ván -> đo bằng play_game.
# Đối thủ Random: chỉ để có ván đầy đủ; ván với Alpha-Beta thường DÀI hơn (đo lại khi có E3 thật).
print("\n" + "=" * 20, "2. TRONG VÁN THẬT: MCTS 1000 it vs Random, 10 ván/bàn", "=" * 20)
GAME_ITERS, GAMES = 1000, 10
game_speed = {}
for m, n, k, name in BOARDS:
    tot_nodes = tot_time = 0.0
    mcts_moves = []
    for g in range(GAMES):
        mcts, rnd = make_mcts(GAME_ITERS, 2 * g), RandomAgent(2 * g + 1)
        opening = random_opening(m, n, random.Random(f"opening-{g // 2}")) if m == 9 else None
        x, o = (mcts, rnd) if g % 2 == 0 else (rnd, mcts)
        r = play_game(x, o, m, n, k, opening)
        nodes = r["nodes_x"] if g % 2 == 0 else r["nodes_o"]
        t = r["time_x"] if g % 2 == 0 else r["time_o"]
        tot_nodes += nodes
        tot_time += t
        mcts_moves.append(nodes / GAME_ITERS)       # mỗi nước MCTS chạy đúng GAME_ITERS vòng
    speed = tot_nodes / tot_time
    avg_moves = statistics.mean(mcts_moves)
    game_speed[name] = (speed, avg_moves)
    print(f"  {name}: {speed:10,.0f} it/s | MCTS đi trung bình {avg_moves:.1f} nước/ván "
          f"(min {min(mcts_moves):.0f}, max {max(mcts_moves):.0f})")
    rows.append({"kind": "game_vs_random", "position": f"{name} ván thật", "m": m, "n": n, "k": k,
                 "iters": GAME_ITERS, "iters_per_sec": round(speed, 1),
                 "mcts_moves_per_game": round(avg_moves, 1), **machine})

# ===================== 3. ƯỚC LƯỢNG NGÂN SÁCH E3 TRÊN 9x9 THEO CÔNG THỨC [LT 5.3] =====================
print("\n" + "=" * 20, "3. ƯỚC LƯỢNG E3 (9x9) [LT 5.3]", "=" * 20)
speed9, moves9 = game_speed["9x9"]
games, n_c, sum_iters = 50, 4, 100 + 200 + 500 + 1000 + 2000 + 5000      # = 8 800, như ví dụ LT 5.3
for label, moves in [("số nước đo được (vs Random)", moves9), ("giả định LT: 25 nước", 25)]:
    T = games * n_c * moves * sum_iters / speed9
    print(f"  {label:30s}: T ≈ 50 × 4 × {moves:.1f} × 8800 / {speed9:,.0f} ≈ {T:,.0f} s ≈ {T/3600:.1f} giờ "
          f"(1 nhân; chia số nhân nếu chạy song song; chưa tính thời gian đối thủ)")

# ===================== 4. GHI CSV + DÒNG CHÉP VÀO LOGBOOK =====================
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
is_new = not OUT_CSV.exists()
with open(OUT_CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["date"])
    if is_new:
        w.writeheader()
    for r in rows:
        w.writerow({**r, "date": time.strftime("%Y-%m-%d %H:%M")})
print(f"\nĐã ghi {len(rows)} dòng vào {OUT_CSV}")

print("\n----- Chép vào docs/logbook.md -----")
print(f"- K19 đo tốc độ MCTS trên {machine['machine']} ({machine['cpu']}, {machine['cores']} nhân, "
      f"Python {machine['python']}):")
for name, (sp, mv) in game_speed.items():
    print(f"  - {name}: {sp:,.0f} it/s trung bình trong ván (MCTS 1000 it vs Random), {mv:.1f} nước MCTS/ván")