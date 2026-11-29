"""E1 (RQ1): số nút của Minimax và Alpha-Beta.

Phần a: bàn 3x3 trống, duyệt đến lá.
Phần b: 30 thế cờ trung cuộc 9x9, độ sâu 1..max_depth, cùng hàm lượng giá và bán kính 1.
Chạy:  python experiments/e1_nodes.py --out results/raw_A
Ghi:   <out>/e1_nodes.csv
"""
import csv
import time
from pathlib import Path

from common import parse_args, midgame_positions

from tttai.game.mnk import MNKState
from tttai.agents.evaluation import evaluate
from tttai.agents.minimax import MinimaxAgent
from tttai.agents.alphabeta import AlphaBetaAgent

INF = float("inf")
COT = ["exp_id", "board", "position_id", "depth", "algo", "value", "nodes", "time"]


def do_minimax(agent, state, depth):
    agent.nodes = 0
    t0 = time.perf_counter()
    v = agent.minimax(state, depth)
    return v, agent.nodes, time.perf_counter() - t0


def do_alphabeta(agent, state, depth):
    agent.nodes = 0
    t0 = time.perf_counter()
    v = agent.alphabeta(state, depth, -INF, INF)
    return v, agent.nodes, time.perf_counter() - t0


def them_tham_so(p):
    p.add_argument("--positions", type=int, default=30, help="số thế cờ 9x9")
    p.add_argument("--max-depth", type=int, default=4, help="độ sâu lớn nhất trên 9x9")


def main():
    args = parse_args(__doc__, them_tham_so)
    out = Path(args.out) / "e1_nodes.csv"
    dong = []

    # ---- Phần a: 3x3 duyệt đến lá ----
    s = MNKState()
    thuat_toan_3 = [
        ("minimax", lambda: do_minimax(MinimaxAgent(), s, None)),
        ("ab_natural", lambda: do_alphabeta(AlphaBetaAgent(ordering="natural"), s, None)),
        ("ab_heuristic", lambda: do_alphabeta(AlphaBetaAgent(ordering="heuristic"), s, None)),
    ]
    for ten, chay in thuat_toan_3:
        v, nodes, t = chay()
        dong.append({"exp_id": "E1", "board": "3x3", "position_id": 0, "depth": "full",
                     "algo": ten, "value": v, "nodes": nodes, "time": round(t, 6)})
        print(f"3x3 {ten:<13s} value={v} nodes={nodes:>7d} time={t:.3f}s")

    # ---- Phần b: 9x9 giới hạn độ sâu ----
    the_co = midgame_positions(args.positions, seed0=0)
    for depth in range(1, args.max_depth + 1):
        t_bat_dau = time.perf_counter()
        for pid, pos in enumerate(the_co):
            ket_qua = {}
            cac_algo = [
                ("minimax", MinimaxAgent(depth=depth, evaluate=evaluate, radius=1), do_minimax),
                ("ab_natural", AlphaBetaAgent(depth=depth, evaluate=evaluate,
                                              ordering="natural", radius=1), do_alphabeta),
                ("ab_eval", AlphaBetaAgent(depth=depth, evaluate=evaluate,
                                           ordering="eval", radius=1), do_alphabeta),
            ]
            for ten, agent, ham in cac_algo:
                v, nodes, t = ham(agent, pos.copy(), depth)
                ket_qua[ten] = v
                dong.append({"exp_id": "E1", "board": "9x9", "position_id": pid,
                             "depth": depth, "algo": ten, "value": v,
                             "nodes": nodes, "time": round(t, 6)})
            if len(set(ket_qua.values())) != 1:
                raise RuntimeError(f"Giá trị khác nhau ở thế cờ {pid}, độ sâu {depth}: {ket_qua}")
        print(f"9x9 độ sâu {depth}: xong {len(the_co)} thế cờ sau "
              f"{time.perf_counter() - t_bat_dau:.1f}s (3 thuật toán cùng giá trị)")

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COT)
        w.writeheader()
        w.writerows(dong)
    print(f"Đã ghi {out} ({len(dong)} dòng)")


if __name__ == "__main__":
    main()