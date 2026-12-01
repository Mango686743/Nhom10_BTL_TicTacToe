"""e0_root_stats.py – E0 (K28): bảng W, N, W/N tại nút gốc (RQ4, Bảng IV) [LT 6.2].

Cấu hình: MCTS UCT gốc, c = √2, rollout ngẫu nhiên, max-N; 100 / 1 000 / 10 000 iteration; 3 seed;
  - thế cờ của đề (3x3): O ở 0, 4; X ở 1, 6; X đi -> nước đúng duy nhất: chặn ô 8;
  - thế cờ 9x9 (k=5) có một nước chặn bắt buộc: O có O O _ O O ở hàng giữa (ô 38, 39, 41, 42), ô 40 trống,
    X ở 4 góc (không đe dọa gì), X đi -> nước đúng duy nhất: chặn ô 40.
Chạy:  python experiments/e0_root_stats.py      (dưới 1 phút)
Kết quả: in bảng ra màn hình + results/raw/e0.csv (mỗi dòng = một con của gốc trong một lần chạy).
Mong đợi [LT 6.2]: ô 8 nhận phần lớn lượt thăm, W/N của nó tiến về 0.5 khi tăng iteration.
"""
import csv
import math
from pathlib import Path

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.game.mnk import MNKState

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/raw/e0.csv"
C = math.sqrt(2)
ITERS = [100, 1000, 10000]
SEEDS = [0, 1, 2]
POSITIONS = {
    #  tên            (m, n, k), các nước từ bàn trống (X đi trước),  nước đúng
    "de_3x3":        ((3, 3, 3), [1, 0, 6, 4], 8),
    "block_9x9":     ((9, 9, 5), [0, 38, 8, 39, 72, 41, 80, 42], 40),
}


def build(board, moves):
    s = MNKState(*board)
    for mv in moves:
        s.play(mv)
    return s


def show(s):
    sym = {1: "X", -1: "O", 0: "."}
    for r in range(s.m):
        print("     " + " ".join(sym[v] for v in s.board[r * s.n:(r + 1) * s.n]))


rows = []
for name, (board, moves, correct) in POSITIONS.items():
    s = build(board, moves)
    print("=" * 72)
    print(f"Thế cờ {name}: {'X' if s.to_move == 1 else 'O'} đi, nước đúng = ô {correct}")
    show(s)
    for it in ITERS:
        chosen = []
        for sd in SEEDS:
            agent = MCTSAgent(UCT(C), RandomRollout(), MaxN(), iterations=it, seed=sd)
            mv = agent.select_move(s)
            chosen.append(mv)
            table = sorted(agent.last_stats()["root"], key=lambda x: -x[1])
            for rank, (m, N, W) in enumerate(table, 1):
                rows.append({"position": name, "iters": it, "seed": sd, "chosen": mv, "rank": rank,
                             "move": m, "N": N, "W": W, "WN": round(W / N, 4) if N else ""})
            if sd == SEEDS[0]:                        # in bảng gốc của seed đầu tiên (5 nhánh N lớn nhất)
                print(f"\n  {it} iteration, seed {sd}: chọn ô {mv}")
                print(f"     {'ô':>4s} {'N':>7s} {'W':>9s} {'W/N':>7s}")
                for m, N, W in table[:5]:
                    print(f"     {m:>4d} {N:>7d} {W:>9.1f} {W / N:>7.3f}")
        ok = sum(m == correct for m in chosen)
        print(f"  -> {it} iteration: chọn đúng ô {correct} ở {ok}/{len(SEEDS)} seed; các nước chọn: {chosen}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nĐã ghi {len(rows)} dòng vào {OUT}")
