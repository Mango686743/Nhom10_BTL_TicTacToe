"""test_uctvp.py – K33: UCT-VP [LT 7.3]. Điều kiện xong K33: λ=0 và phương sai tối đa -> trùng UCT gốc.

Chạy:  python -m pytest tests/test_uctvp.py -v
"""
import math
import random

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent, Node
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.agents.uctvp import UCTVP, MCTSAgentVP
from tttai.game.mnk import MNKState


def node(N, W, W2):
    n = Node(move=0, parent=None, untried_moves=[], player_just_moved=1)
    n.N, n.W, n.W2 = N, W, W2
    return n


def make_state(m, n, k, moves):
    s = MNKState(m, n, k)
    for mv in moves:
        s.play(mv)
    return s


# ----- 1. Trường hợp đặc biệt = UCT gốc (điều kiện xong K33) -----
def test_lambda0_max_variance_equals_uct():
    """Nửa thắng nửa thua (điểm 0/1) -> phương sai 1/4 lớn nhất -> ρ = 1 -> đúng điểm UCT gốc."""
    for c in (0.5, 1.0, math.sqrt(2), 2.0):
        for parent_n, n in [(10, 2), (100, 10), (5000, 400)]:
            p, ch = node(parent_n, 0, 0), node(n, n / 2, n / 2)        # W2 = W vì điểm 0/1: r² = r
            assert math.isclose(UCTVP(c, True, 0.0).score(p, ch), UCT(c).score(p, ch), rel_tol=1e-12)


def test_no_variance_no_prior_equals_uct_everywhere():
    """Cấu hình 'UCT' của ablation (tắt cả hai thành phần) phải trùng UCT gốc với MỌI nút."""
    rng = random.Random(0)
    for _ in range(500):
        n = rng.randint(1, 300)
        w = rng.randint(0, 2 * n) / 2                                    # bội số của 0.5 (thắng/hòa/thua)
        ch = node(n, w, rng.uniform(w / 2, w) if w else 0.0)
        p = node(n + rng.randint(1, 3000), 0, 0)
        assert math.isclose(UCTVP(1.4, False, 0.0).score(p, ch), UCT(1.4).score(p, ch), rel_tol=1e-12)


def test_unvisited_child_is_infinite():
    assert UCTVP().score(node(10, 0, 0), node(0, 0, 0)) == math.inf


# ----- 2. Thành phần phương sai ρ -----
def test_rho_shrinks_for_stable_branch():
    """Nhánh luôn hòa (mọi điểm 0.5 -> phương sai 0), đã thăm nhiều -> ρ < 1: bớt khám phá nhánh chắc chắn hòa."""
    vp = UCTVP(use_variance=True)
    p, ch = node(1000, 0, 0), node(500, 250, 125)                       # W = 0.5·500, W2 = 0.25·500
    assert 0 < vp.rho(p, ch) < 1


def test_neglected_branch_returns_to_full_exploration():
    """Tính hội tụ [LT 7.3.3, ý 1]: N_i cố định, N_parent -> ∞ thì ρ -> 1 (khám phá trở lại như UCT)."""
    vp = UCTVP(use_variance=True)
    ch = node(50, 25, 12.5)                                             # ổn định
    rhos = [vp.rho(node(np_, 0, 0), ch) for np_ in (60, 10**3, 10**6, 10**12)]
    assert rhos == sorted(rhos) and rhos[-1] == 1.0


# ----- 3. Thành phần tiên nghiệm H -----
def test_prior_term_vanishes_as_visits_grow():
    """[LT 7.3.3, ý 2]: λH/(N+1) -> 0 khi N -> ∞: heuristic sai chỉ làm chậm lúc đầu."""
    vp = UCTVP(use_variance=False, lam=2.0)
    base = UCTVP(use_variance=False, lam=0.0)
    gaps = []
    for n in (1, 10, 100, 10_000):
        ch, p = node(n, n / 2, n / 2), node(10 * n, 0, 0)
        ch._H = 0.9
        gaps.append(vp.score(p, ch) - base.score(p, ch))
    assert gaps == sorted(gaps, reverse=True) and gaps[-1] < 1e-3


def test_prior_prefers_forced_block_on_9x9():
    """Thế 9x9: O có O O _ O O (ô 38,39,41,42), X đi. Đặt X vào 40 phá các cửa sổ 4 quân của O
    -> move_delta lớn nhất -> H(40) cao nhất trong các con của gốc. Kiểm tra cả việc dựng lại bàn cờ lẫn góc nhìn."""
    s = make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])
    vp = UCTVP(lam=1.0, tau=50.0)
    vp.root_state = s                                   # việc MCTSAgentVP làm ở đầu select_move
    root_children = {}
    # dựng gốc + mọi con (một nước X) rồi tính H của từng con
    root = Node(move=None, parent=None, untried_moves=[], player_just_moved=-s.to_move)
    for mv in s.legal_moves():
        ch = Node(move=mv, parent=root, untried_moves=[], player_just_moved=s.to_move)
        root_children[mv] = vp.prior(ch)
    assert max(root_children, key=root_children.get) == 40
    assert all(0 < h < 1 for h in root_children.values())


def test_state_not_modified_and_reproducible():
    s = make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])
    before = (list(s.board), s.to_move)
    runs = [MCTSAgentVP(UCTVP(lam=1.0, tau=50.0), RandomRollout(), MaxN(), iterations=200, seed=3)
            for _ in range(2)]
    moves = [a.select_move(s) for a in runs]
    assert (list(s.board), s.to_move) == before
    assert moves[0] == moves[1] and runs[0].last_stats()["root"] == runs[1].last_stats()["root"]


# ----- 4. Hồi quy: không làm hỏng MCTS trên thế cờ của đề -----
def test_uctvp_lambda0_still_blocks_on_de_position():
    s = make_state(3, 3, 3, [1, 0, 6, 4])
    picks = {MCTSAgentVP(UCTVP(use_variance=True, lam=0.0), RandomRollout(), MaxN(), iterations=100, seed=sd)
             .select_move(s) for sd in range(50)}
    assert picks == {8}


def test_ablation_uct_config_plays_identically_to_plain_uct():
    """Cấu hình 'UCT' của ablation + MCTSAgentVP phải cho ĐÚNG cây như MCTSAgent + UCT gốc (cùng seed)."""
    s = make_state(3, 3, 3, [4])
    a = MCTSAgent(UCT(1.4), RandomRollout(), MaxN(), iterations=300, seed=5)
    b = MCTSAgentVP(UCTVP(1.4, False, 0.0), RandomRollout(), MaxN(), iterations=300, seed=5)
    a.select_move(s)
    b.select_move(s)
    assert a.last_stats()["root"] == b.last_stats()["root"]


def test_rho_exact_value_by_hand():
    """Tính tay: nhánh luôn hòa, N_i = 500, N_parent = 1000 -> σ̂² = 0,
    V = sqrt(2·ln 1000 / 500) = sqrt(0.027631) = 0.166226, ρ = sqrt(4V) = sqrt(0.664904) = 0.815416."""
    vp = UCTVP(use_variance=True)
    assert math.isclose(vp.rho(node(1000, 0, 0), node(500, 250, 125)), 0.815416, rel_tol=1e-5)


def test_prior_rebuilds_board_along_the_path():
    """Nút tầng 2 (X đánh 40 rồi O đánh 37): H phải tính trên bàn ĐÃ có X ở 40,
    không phải trên bàn gốc. Ô 37 nằm cạnh 38, 39 của O; X ở 40 làm chết các cửa sổ O qua 37-40 -> Δ khác hẳn."""
    from tttai.agents.evaluation import move_delta
    s = make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])     # X đi
    vp = UCTVP(lam=1.0, tau=50.0)
    vp.root_state = s
    root = Node(move=None, parent=None, untried_moves=[], player_just_moved=-s.to_move)
    x40 = Node(move=40, parent=root, untried_moves=[], player_just_moved=1)
    o37 = Node(move=37, parent=x40, untried_moves=[], player_just_moved=-1)
    after = s.copy()
    after.play(40)
    h = lambda st: 1 / (1 + math.exp(-move_delta(st, 37, -1) / 50.0))
    assert math.isclose(vp.prior(o37), h(after), rel_tol=1e-12)
    assert not math.isclose(h(after), h(s), rel_tol=1e-6)          # chứng tỏ test phân biệt được hai cách
