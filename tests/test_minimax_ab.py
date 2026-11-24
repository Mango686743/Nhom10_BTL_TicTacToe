import random

from tttai.game.mnk import MNKState
from tttai.agents.minimax import MinimaxAgent
from tttai.agents import solver


def tao_the_co(moves):
    s = MNKState()
    for mv in moves:
        s.play(mv)
    return s


def test_minimax_ban_trong_gia_tri_va_so_nut():
    agent = MinimaxAgent()
    v = agent.minimax(MNKState(), None)
    assert v == 0
    assert agent.nodes == 549946


def test_minimax_thang_ngay():
    s = tao_the_co([0, 3, 1, 4])
    agent = MinimaxAgent()
    assert agent.select_move(s) == 2


def test_minimax_chan_nuoc_thang():
    s = tao_the_co([0, 4, 8, 2])
    agent = MinimaxAgent()
    assert agent.select_move(s) == 6


def test_minimax_vi_du_cua_de():
    s = tao_the_co([1, 0, 6, 4])
    agent = MinimaxAgent()
    for seed in range(5):
        agent.rng.seed(seed)
        assert agent.select_move(s) == 8


def test_select_move_khong_lam_hong_ban_co():
    s = tao_the_co([1, 0, 6, 4])
    truoc = s.board[:]
    MinimaxAgent().select_move(s)
    assert s.board == truoc


def test_solver_ban_trong():
    s = MNKState()
    assert solver.value(s) == 0
    assert solver.optimal_moves(s) == set(range(9))


def test_solver_vi_du_cua_de():
    s = tao_the_co([1, 0, 6, 4])
    assert solver.value(s) == 0
    assert solver.optimal_moves(s) == {8}

    
def test_solver_khop_minimax():
    rng = random.Random(42)
    agent = MinimaxAgent()
    for _ in range(100):
        s = MNKState()
        for _ in range(rng.randint(2, 6)):
            if s.is_terminal():
                break
            s.play(rng.choice(s.legal_moves()))
        assert solver.value(s) == agent.minimax(s, None)


