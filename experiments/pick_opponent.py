import csv
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from tttai.agents.base import Agent
from tttai.agents.evaluation import evaluate, candidate_moves
from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.arena import play_match

OUT = Path("results/raw/k18_ladder.csv")
SO_VAN = 20          # 10 khai cuộc x 2 màu
M, N, K = 9, 9, 5


class RandomNear(Agent):
    """Đối thủ yếu nhất: đi ngẫu nhiên vào ô gần quân đã có."""

    def __init__(self, seed=0):
        self.name = "RandomNear"
        self.rng = random.Random(seed)

    def reset(self, seed):
        self.rng = random.Random(seed)

    def select_move(self, state):
        return self.rng.choice(candidate_moves(state, 1))


def ab(depth):
    return AlphaBetaAgent(depth=depth, evaluate=evaluate, ordering="eval", radius=1)


def wilson(p, n, z=1.96):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ p trên n ván [KTN 5.5]."""
    tam = (p + z * z / (2 * n)) / (1 + z * z / n)
    nua = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return tam - nua, tam + nua


def tom_tat(exp_id):
    """Đọc CSV, tính thắng/hòa/thua và tỷ lệ điểm của A cho một trận."""
    thang = hoa = thua = 0
    with open(OUT, newline="") as f:
        for row in csv.DictReader(f):
            if row["exp_id"] != exp_id:
                continue
            if row["result_a"] == "win":
                thang += 1
            elif row["result_a"] == "draw":
                hoa += 1
            else:
                thua += 1
    n = thang + hoa + thua
    diem = (thang + 0.5 * hoa) / n
    lo, hi = wilson(diem, n)
    return thang, hoa, thua, diem, lo, hi


TRAN = [
    ("d1_vs_random", "AB-d1", lambda: ab(1), "RandomNear", lambda: RandomNear()),
    ("d2_vs_d1",     "AB-d2", lambda: ab(2), "AB-d1",      lambda: ab(1)),
    ("d3_vs_d2",     "AB-d3", lambda: ab(3), "AB-d2",      lambda: ab(2)),
    ("d3_vs_d1",     "AB-d3", lambda: ab(3), "AB-d1",      lambda: ab(1)),
    ("d4_vs_d2",     "AB-d4", lambda: ab(4), "AB-d2",      lambda: ab(2)),
]

if __name__ == "__main__":
    if OUT.exists():
        OUT.unlink()

    for i, (exp_id, ten_a, tao_a, ten_b, tao_b) in enumerate(TRAN):
        t0 = time.perf_counter()
        play_match(tao_a(), tao_b(), SO_VAN, M, N, K,
                   seed0=1000 * i, out_csv=OUT, exp_id=exp_id,
                   config_a=ten_a, config_b=ten_b, random_open=True)
        thang, hoa, thua, diem, lo, hi = tom_tat(exp_id)
        print(f"{ten_a:>6s} vs {ten_b:<10s}: thắng {thang:2d}  hòa {hoa:2d}  thua {thua:2d}"
              f" | điểm {diem:.2f}  KTC95% [{lo:.2f}; {hi:.2f}]"
              f" | {time.perf_counter() - t0:5.1f} s")