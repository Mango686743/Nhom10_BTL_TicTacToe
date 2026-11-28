"""Chạy thử để chọn đối thủ cố định cho E3 trên 9x9 (tránh hiệu ứng sàn/trần).
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")

from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.agents.evaluation import evaluate
from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import play_game, random_opening
from pick_opponent import RandomNear


def mcts(iters, c=1.4):
    return lambda seed: MCTSAgent(UCT(c), RandomRollout(), MaxN(),
                                  iterations=iters, seed=seed)


def ab(depth):
    return lambda seed: AlphaBetaAgent(depth=depth, evaluate=evaluate,
                                       ordering="eval", radius=1, seed=seed)


def thu(ten, tao_a, tao_b, so_van):
    """A đấu B trên 9x9, đổi màu mỗi ván, mỗi khai cuộc dùng cho 2 ván liền nhau."""
    thang = hoa = thua = tong_nuoc = 0
    t0 = time.perf_counter()
    for g in range(so_van):
        a, b = tao_a(g), tao_b(1000 + g)
        opening = random_opening(9, 9, random.Random(g // 2))
        x, o = (a, b) if g % 2 == 0 else (b, a)
        r = play_game(x, o, 9, 9, 5, opening)
        ket_qua = r["winner"] * (1 if g % 2 == 0 else -1)
        thang += ket_qua == 1
        hoa += ket_qua == 0
        thua += ket_qua == -1
        tong_nuoc += len(r["moves"])
    diem = (thang + 0.5 * hoa) / so_van
    dong = (f"{ten:<32s} thắng {thang:2d} hòa {hoa:2d} thua {thua:2d} | điểm {diem:.2f}"
            f" | {tong_nuoc / so_van:4.1f} nước/ván | {time.perf_counter() - t0:4.0f} s")
    print(dong)
    return dong


if __name__ == "__main__":
    ket_qua = []

    def nhom(tieu_de):
        print(tieu_de)
        ket_qua.append(tieu_de)

    nhom("--- Đối thủ Alpha-Beta ---")
    ket_qua.append(thu("MCTS 1000 it vs AB-d2", mcts(1000), ab(2), 6))
    ket_qua.append(thu("MCTS 5000 it vs AB-d2", mcts(5000), ab(2), 6))
    ket_qua.append(thu("MCTS 5000 it vs AB-d1", mcts(5000), ab(1), 6))
    nhom("--- Đối thủ RandomNear ---")
    ket_qua.append(thu("MCTS 100 it vs RandomNear", mcts(100), lambda s: RandomNear(s), 10))
    ket_qua.append(thu("MCTS 1000 it vs RandomNear", mcts(1000), lambda s: RandomNear(s), 10))
    nhom("--- Đối thủ MCTS chuẩn (c=1.4, 1000 it) ---")
    ket_qua.append(thu("MCTS 200 it vs chuẩn", mcts(200), mcts(1000), 10))
    ket_qua.append(thu("MCTS 5000 it vs chuẩn", mcts(5000), mcts(1000), 10))
    ket_qua.append(thu("MCTS c=0.5, 1000 it vs chuẩn", mcts(1000, 0.5), mcts(1000), 10))

    out = Path("results/k20_pilot_e3.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ket_qua), encoding="utf-8")
    print(f"\nĐã ghi {out}")