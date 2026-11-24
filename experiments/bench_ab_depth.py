"""Đo số nút và thời gian mỗi nước của Alpha-Beta trên 9x9 ở độ sâu 1-4."""
import random
import sys
import time

sys.path.insert(0, "src")

from tttai.game.mnk import MNKState
from tttai.agents.evaluation import evaluate, candidate_moves
from tttai.agents.alphabeta import AlphaBetaAgent


def the_co_trung_cuoc(seed, so_nuoc=10):
    rng = random.Random(seed)
    s = MNKState(9, 9, 5)
    while s.num_moves < so_nuoc and not s.is_terminal():
        s.play(rng.choice(candidate_moves(s, 1)))
    return s


the_co = [the_co_trung_cuoc(seed) for seed in range(5)]
print("do_sau | thu_tu    | so_nut_TB | giay_TB")
for depth in [1, 2, 3, 4]:
    for ordering in ["natural", "eval"]:
        tong_nut = 0
        tong_gio = 0.0
        for s in the_co:
            agent = AlphaBetaAgent(depth=depth, evaluate=evaluate,
                                   ordering=ordering, radius=1)
            t0 = time.perf_counter()
            agent.select_move(s)
            tong_gio += time.perf_counter() - t0
            tong_nut += agent.last_stats()["nodes"]
        n = len(the_co)
        print(f"{depth:6d} | {ordering:9s} | {tong_nut / n:9.0f} | {tong_gio / n:7.3f}")