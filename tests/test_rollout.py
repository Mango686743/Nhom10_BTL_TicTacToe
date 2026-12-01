"""test_rollout.py – Kiểm thử rollout (K24): luật thắng ngay / chặn ngay / lân cận của HeuristicRollout.

Chạy:  python -m pytest tests/test_rollout.py -v
"""
import math
import random
from collections import Counter

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import HeuristicRollout, RandomRollout, neighbors
from tttai.agents.selection import UCT
from tttai.game.mnk import MNKState

SEEDS = range(200)


def make_state(m, n, k, moves):
    s = MNKState(m, n, k)
    for mv in moves:
        s.play(mv)
    return s


def picks(state, epsilon=0.0, seeds=SEEDS):
    """Phân bố nước mà choose() chọn qua nhiều seed (không sửa state)."""
    ro = HeuristicRollout(epsilon=epsilon)
    return Counter(ro.choose(state, random.Random(sd)) for sd in seeds)


# ===== Thế cờ 3x3 (giống test_mcts) =====
WIN_NOW_3 = [0, 3, 1, 4]      # X X . / O O . / . . .   X đi: thắng ở 2 (O cũng dọa ở 5)
BLOCK_NOW_3 = [1, 0, 5, 3]    # O X . / O . X / . . .   X đi: không thắng ngay, phải chặn 6

# ===== Thế cờ 9x9, k=5: X có 4 quân hàng 4 với một ô trống ở giữa (X X _ X X), O ở 4 góc =====
#  ô 38, 39, 41, 42 là X; ô 40 trống; O ở 0, 8, 72, 80 (không đe dọa gì)
GAP_9 = [38, 0, 39, 8, 41, 72, 42]          # sau 7 nước: O đi -> O phải chặn 40
GAP_9_X = GAP_9 + [80]                      # thêm O80: X đi -> X thắng ở 40


# ----- 1. Thắng ngay -----
def test_takes_immediate_win_3x3():
    """Có nước thắng ngay (dù đối thủ cũng đang dọa) -> luôn chọn nước thắng."""
    assert picks(make_state(3, 3, 3, WIN_NOW_3)) == {2: len(SEEDS)}


def test_takes_immediate_win_with_gap_9x9():
    """X X _ X X: ô giữa hoàn thành 5 quân dù hai bên ô đó là hai đoạn rời -> kiểm tra đếm cả 2 chiều."""
    assert picks(make_state(9, 9, 5, GAP_9_X)) == {40: len(SEEDS)}


# ----- 2. Chặn ngay -----
def test_blocks_immediate_threat_3x3():
    assert picks(make_state(3, 3, 3, BLOCK_NOW_3)) == {6: len(SEEDS)}


def test_blocks_immediate_threat_9x9():
    """O không có nước thắng, X dọa ở 40 -> O phải chặn 40."""
    assert picks(make_state(9, 9, 5, GAP_9)) == {40: len(SEEDS)}


# ----- 3. Lân cận bán kính 1 -----
def test_neighbourhood_only_when_no_tactic():
    """9x9 chỉ có X ở tâm (40), epsilon=0: O chỉ được chọn trong 8 ô quanh tâm, và cả 8 ô đều xuất hiện."""
    s = make_state(9, 9, 5, [40])
    got = picks(s, seeds=range(400))
    assert set(got) == set(neighbors(40, 9, 9, 1))


def test_epsilon_one_is_fully_random():
    """epsilon=1: bỏ qua mọi luật -> có nước nằm NGOÀI lân cận (chứng tỏ nhánh epsilon hoạt động)."""
    s = make_state(9, 9, 5, [40])
    got = picks(s, epsilon=1.0, seeds=range(400))
    assert set(got) - set(neighbors(40, 9, 9, 1)), "epsilon=1 nhưng chỉ chọn trong lân cận"


def test_empty_board_returns_legal_move():
    s = MNKState(9, 9, 5)
    assert all(mv in s.legal_moves() for mv in picks(s, seeds=range(20)))


# ----- 4. run() -----
def test_run_plays_to_end_and_returns_winner():
    for (m, n, k) in [(3, 3, 3), (5, 5, 5), (9, 9, 5)]:
        for sd in range(5):
            s = MNKState(m, n, k)
            w = HeuristicRollout().run(s, random.Random(sd))
            assert s.is_terminal() and w == s.winner() and w in (1, -1, 0)


def test_run_on_terminal_state_returns_winner_without_moving():
    """Nút kết thúc trong MCTS: rollout không được đánh thêm, phải trả về winner ngay."""
    s = make_state(3, 3, 3, [0, 3, 1, 4, 2])          # X thắng hàng trên
    board_before = list(s.board)
    assert HeuristicRollout().run(s, random.Random(0)) == 1
    assert list(s.board) == board_before


def test_reproducible_with_same_seed():
    a = [HeuristicRollout().run(MNKState(9, 9, 5), random.Random(7)) for _ in range(3)]
    s1, s2 = MNKState(9, 9, 5), MNKState(9, 9, 5)
    HeuristicRollout().run(s1, random.Random(7))
    HeuristicRollout().run(s2, random.Random(7))
    assert s1.board == s2.board and len(set(a)) == 1


def test_heuristic_draws_more_than_random_on_3x3():
    """Hai bên biết chặn nhau -> hòa nhiều hơn hẳn. Đo trước 20 000 rollout từ bàn 3x3 trống:
    ngẫu nhiên hòa 12.7%, heuristic (eps=0.1) hòa 48.4%. Ngưỡng 35%: xa cả hai mốc."""
    R = 5000
    rng_r, rng_h = random.Random(1), random.Random(2)
    draw_r = sum(RandomRollout().run(MNKState(3, 3, 3), rng_r) == 0 for _ in range(R)) / R
    draw_h = sum(HeuristicRollout().run(MNKState(3, 3, 3), rng_h) == 0 for _ in range(R)) / R
    assert draw_r < 0.2 and draw_h > 0.35, f"hòa: random {draw_r:.3f}, heuristic {draw_h:.3f}"


# ----- 5. Cắm vào MCTS -----
def test_mcts_with_heuristic_rollout_blocks_on_de_position():
    """MCTS + rollout heuristic, thế cờ của đề, 100 iteration, 50 seed -> luôn chặn ô 8."""
    s = make_state(3, 3, 3, [1, 0, 6, 4])
    got = Counter(MCTSAgent(UCT(math.sqrt(2)), HeuristicRollout(), MaxN(), iterations=100, seed=sd)
                  .select_move(s) for sd in range(50))
    assert got == {8: 50}, dict(got)