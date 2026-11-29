import sys

sys.path.insert(0, "experiments")

from common import all_states_3x3, midgame_positions, wilson

from tttai.agents.evaluation import evaluate
from tttai.agents.minimax import MinimaxAgent
from tttai.agents.alphabeta import AlphaBetaAgent

INF = float("inf")


def test_so_trang_thai_chua_ket_thuc():
    cac = all_states_3x3()
    assert len(cac) == 4520
    assert sum(1 for s in cac if s.to_move == 1) == 2423
    assert all(not s.is_terminal() for s in cac)


def test_the_co_trung_cuoc():
    cac = midgame_positions(5, seed0=0)
    assert len(cac) == 5
    assert all(not s.is_terminal() and 6 <= s.num_moves <= 12 for s in cac)
    assert [s.board for s in cac] == [s.board for s in midgame_positions(5, seed0=0)]


def test_minimax_ban_kinh_bang_alphabeta_9x9():
    for s in midgame_positions(5, seed0=0):
        for depth in (1, 2, 3):
            mm = MinimaxAgent(depth=depth, evaluate=evaluate, radius=1)
            ab = AlphaBetaAgent(depth=depth, evaluate=evaluate, ordering="eval", radius=1)
            assert mm.minimax(s.copy(), depth) == ab.alphabeta(s.copy(), depth, -INF, INF)


def test_wilson():
    lo, hi = wilson(1.0, 3)
    assert abs(lo - 0.4385) < 1e-3 and hi == 1.0
    lo, hi = wilson(0.6, 50)
    assert abs(lo - 0.462) < 1e-3 and abs(hi - 0.724) < 1e-3