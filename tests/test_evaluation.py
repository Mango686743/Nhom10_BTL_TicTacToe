import random

import pytest

from tttai.game.mnk import MNKState, X, O
from tttai.agents.evaluation import (get_windows, window_score, evaluate,
                                     move_delta, candidate_moves)
from tttai.agents.alphabeta import AlphaBetaAgent


# ---------------- Hàm lượng giá ----------------

def test_so_cua_so_9x9():
    windows, cell_windows = get_windows(9, 9, 5)
    assert len(windows) == 140
    assert len(cell_windows[40]) == 20
    assert len(cell_windows[0]) == 3


def test_cua_so_chet_va_song():
    board = [X, X, 0, 0, 0, O, 0, 0, 0]
    assert window_score(board, (0, 1, 2, 3, 4)) == 10
    assert window_score(board, (1, 2, 3, 4, 5)) == 0
    assert window_score(board, (5, 6, 7, 8, 4)) == -1


def test_ba_mo_hon_ba_bi_chan():
    s = MNKState(1, 9, 5)
    for i in (3, 4, 5):
        s.board[i] = X
    assert evaluate(s) == 320
    s.board[2] = O
    assert evaluate(s) == 110


def test_move_delta_khop_evaluate():
    rng = random.Random(1)
    for _ in range(50):
        s = MNKState(9, 9, 5)
        for _ in range(rng.randint(0, 12)):
            if s.is_terminal():
                break
            s.play(rng.choice(s.legal_moves()))
        if s.is_terminal():
            continue
        player = s.to_move
        mv = rng.choice(s.legal_moves())
        truoc = evaluate(s)
        delta = move_delta(s, mv, player)
        board_truoc = s.board[:]
        s.board[mv] = player
        sau = evaluate(s)
        s.board[mv] = 0
        assert delta == (sau - truoc) * player
        assert s.board == board_truoc


def test_candidate_moves():
    s = MNKState(9, 9, 5)
    assert candidate_moves(s, 1) == [40]
    s.play(40)
    assert sorted(candidate_moves(s, 1)) == [30, 31, 32, 39, 41, 48, 49, 50]
    assert len(candidate_moves(s, 2)) == 24



# ---------------- 10 thế cờ chiến thuật 9x9 ----------------

def dat_quan(xs, os_):
    s = MNKState(9, 9, 5)
    for x_mv, o_mv in zip(xs, os_):
        s.play(x_mv)
        s.play(o_mv)
    return s


GOC = [0, 8, 72, 80]

THE_CO = [
    ("X thắng ngang",        [38, 39, 40, 41], GOC,               {37, 42}),
    ("X thắng dọc",          [13, 22, 31, 40], GOC,               {4, 49}),
    ("X thắng chéo chính",   [20, 30, 40, 50], GOC,               {10, 60}),
    ("X thắng chéo phụ",     [24, 32, 40, 48], GOC,               {16, 56}),
    ("X thắng ô giữa",       [38, 39, 41, 42], GOC,               {40}),
    ("X thắng sát mép",      [0, 1, 2, 3],     [72, 73, 79, 80],  {4}),
    ("X chặn ngang",         [37, 0, 8, 72],   [38, 39, 40, 41],  {42}),
    ("X chặn dọc",           [4, 0, 8, 72],    [13, 22, 31, 40],  {49}),
    ("X chặn chéo có khe",   [0, 8, 72, 76],   [20, 30, 50, 60],  {40}),
    ("Thắng trước khi chặn", [0, 1, 2, 3],     [72, 73, 74, 75],  {4}),
]


@pytest.mark.parametrize("ten, xs, os_, dung", THE_CO)
def test_alphabeta_do_sau_2_chien_thuat(ten, xs, os_, dung):
    s = dat_quan(xs, os_)
    assert s.to_move == X and not s.is_terminal()
    agent = AlphaBetaAgent(depth=2, evaluate=evaluate, ordering="eval", radius=1)
    assert agent.select_move(s) in dung


def test_dao_sau_lap_co_gioi_han_thoi_gian():
    s = dat_quan([37, 0, 8, 72], [38, 39, 40, 41])
    agent = AlphaBetaAgent(evaluate=evaluate, ordering="eval", radius=1, time_limit=0.5)
    truoc = s.board[:]
    assert agent.select_move(s) == 42
    assert agent.last_stats()["depth"] >= 1
    assert agent.last_stats()["time"] < 1.5
    assert s.board == truoc