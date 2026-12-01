"""test_final_move.py – max-N và max-W/N (K28, dùng cho E4)."""
import random

from tttai.agents.final_move import MaxN, MaxWN


class Child:
    def __init__(self, move, N, W):
        self.move, self.N, self.W = move, N, W


class Root:
    def __init__(self, children):
        self.children = children


def test_maxN_picks_most_visited_and_maxWN_picks_best_ratio():
    """Ô 2 mới thăm 1 lần và tình cờ thắng (W/N = 1.0) -> max-W/N chọn 2; max-N chọn ô 5 (thăm nhiều nhất).
    Đây chính là điểm yếu của max-W/N mà E4 đo [KTN 7.7]."""
    root = Root([Child(2, 1, 1.0), Child(5, 50, 30.0), Child(8, 49, 29.0)])
    assert MaxN().pick(root, random.Random(0)) == 5
    assert MaxWN().pick(root, random.Random(0)) == 2


def test_maxWN_ignores_unvisited_and_breaks_ties_randomly():
    root = Root([Child(0, 0, 0.0), Child(3, 4, 2.0), Child(7, 2, 1.0)])     # 3 và 7 cùng W/N = 0.5
    picks = {MaxWN().pick(root, random.Random(sd)) for sd in range(100)}
    assert picks == {3, 7}
