"""test_tactical.py – MCTS kiểm tra thắng/chặn ngay trong cây (cải tiến cho demo, tactical.py)."""
import json
from pathlib import Path

from tttai.agents.final_move import MaxN
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.agents.tactical import TacticalMCTSAgent, tactical_moves
from tttai.agents.uctvp import MCTSAgentVP, UCTVP
from tttai.game.mnk import MNKState

ROOT = Path(__file__).resolve().parents[1]


def make_state(m, n, k, moves):
    s = MNKState(m, n, k)
    for mv in moves:
        s.play(mv)
    return s


# ----- 1. Luật cắt tỉa tại một nút -----
def test_only_winning_moves_when_a_win_exists():
    """X X . / O O . / . . .  X đi: thắng ở 2 (dù O dọa ở 5) -> chỉ giữ [2]."""
    assert tactical_moves(make_state(3, 3, 3, [0, 3, 1, 4])) == [2]


def test_only_blocks_when_opponent_threatens():
    """O X . / O . X / . . .  X đi, không thắng ngay, O dọa cột 0-3-6 -> chỉ giữ [6]."""
    assert tactical_moves(make_state(3, 3, 3, [1, 0, 5, 3])) == [6]


def test_gap_block_on_9x9():
    """O O _ O O ở hàng giữa (ô 38, 39, 41, 42), X đi -> chỉ giữ ô chặn 40."""
    assert tactical_moves(make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])) == [40]


def test_double_threat_keeps_both_blocks():
    """X: 0, 2, 6 ; O: 1, 3, 4 (đánh lần lượt 0,1,2,3,6,4), X đi. X không thắng ngay;
    O dọa ở 5 (hàng 3-4-5) và 7 (cột 1-4-7) -> giữ CẢ HAI ô chặn (đằng nào cũng thua, nhưng không bỏ sót).
    Thế cờ này được tìm bằng cách duyệt mọi chuỗi 6 nước trên 3x3."""
    assert tactical_moves(make_state(3, 3, 3, [0, 1, 2, 3, 6, 4])) == [5, 7]


def test_no_tactic_keeps_all_legal_moves():
    s = make_state(9, 9, 5, [40])
    assert tactical_moves(s) == s.legal_moves()


def test_terminal_state_has_no_moves():
    assert tactical_moves(make_state(3, 3, 3, [0, 3, 1, 4, 2])) == []


# ----- 2. Hành vi của tác tử -----
def test_runs_normally_without_tactics_at_root():
    """Bàn trống 3x3 (không có thắng/chặn ngay ở gốc): tìm kiếm chạy bình thường, tổng N = số iteration."""
    s = MNKState(3, 3, 3)
    a = TacticalMCTSAgent(UCT(1.4), RandomRollout(), MaxN(), iterations=300, seed=0)
    mv = a.select_move(s)
    assert mv in s.legal_moves()
    assert sum(N for _, N, _ in a.last_stats()["root"]) == 300


def test_forced_block_found_with_tiny_budget():
    """MCTS thường bỏ lỡ nước chặn này ở 100 và 1000 iteration (Bảng IV, E0). Bản chiến thuật: luôn chặn, kể cả 20 iteration."""
    s = make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])
    assert {TacticalMCTSAgent(UCT(1.4), RandomRollout(), MaxN(), iterations=20, seed=sd).select_move(s)
            for sd in range(10)} == {40}


def test_all_tactical_positions_k36():
    """Bộ 20 thế cờ chiến thuật 9x9 (K36): đã đo 60/60 (3 seed, 2000 it); MCTS thường: 39/60."""
    positions = json.load(open(ROOT / "positions/tactics_9x9.json"))
    ok = 0
    for p in positions:
        s = make_state(p["m"], p["n"], p["k"], p["moves"])
        agent = TacticalMCTSAgent(UCTVP(0.25, False, 2.0, 88.75), RandomRollout(), MaxN(),
                                  iterations=2000, seed=0)
        ok += agent.select_move(s) == p["answer"]
    assert ok == len(positions), f"{ok}/{len(positions)}"


def test_state_not_modified():
    s = make_state(9, 9, 5, [0, 38, 8, 39, 72, 41, 80, 42])
    before = (list(s.board), s.to_move)
    TacticalMCTSAgent(UCTVP(0.25, False, 2.0, 88.75), RandomRollout(), MaxN(), iterations=200, seed=1).select_move(s)
    assert (list(s.board), s.to_move) == before
