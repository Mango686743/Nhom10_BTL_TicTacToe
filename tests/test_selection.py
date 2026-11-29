"""Test cho các công thức chọn nút V1-V4 trong selection.py (K29)."""
import math

import pytest

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent, Node
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT, UCTLog, UCTNoLog, UCTPoly
from tttai.game.mnk import MNKState

CAC_BIEN_THE = [UCT, UCTLog, UCTNoLog, UCTPoly]


def tao_nut(N, W):
    """Tạo một nút giả chỉ có N và W (các trường khác không dùng khi chấm điểm)."""
    nut = Node(move=None, parent=None, untried_moves=[], player_just_moved=1)
    nut.N = N
    nut.W = W
    return nut


# ----- 1. Con chưa thăm luôn được ưu tiên -----
@pytest.mark.parametrize("Lop", CAC_BIEN_THE)
def test_con_chua_tham_diem_vo_cuc(Lop):
    assert Lop(c=1.0).score(tao_nut(10, 5), tao_nut(0, 0)) == math.inf


# ----- 2. Đúng công thức: cha N=100, con N=10, W=6 -> Q = 0.6, c = 2 -----
@pytest.mark.parametrize("Lop, kham_pha", [
    (UCT,      2 * math.sqrt(math.log(100) / 10)),
    (UCTLog,   2 * math.log(100) / 10),
    (UCTNoLog, 2 / math.sqrt(10)),
    (UCTPoly,  2 * math.sqrt(100) / 11),
])
def test_dung_cong_thuc(Lop, kham_pha):
    diem = Lop(c=2.0).score(tao_nut(100, 60), tao_nut(10, 6))
    assert diem == pytest.approx(0.6 + kham_pha)


# ----- 3. c = 0: chỉ còn khai thác, điểm = Q -----
@pytest.mark.parametrize("Lop", CAC_BIEN_THE)
def test_c_bang_0_chi_con_Q(Lop):
    assert Lop(c=0.0).score(tao_nut(100, 60), tao_nut(10, 7)) == pytest.approx(0.7)


# ----- 4. Con được thăm càng nhiều thì số hạng khám phá càng nhỏ -----
@pytest.mark.parametrize("Lop", CAC_BIEN_THE)
def test_kham_pha_giam_theo_N_con(Lop):
    cha = tao_nut(1000, 500)
    p = Lop(c=1.0)
    # Cùng Q = 0.5, chỉ khác N_i -> chênh lệch điểm chỉ do số hạng khám phá.
    diem = [p.score(cha, tao_nut(n, n / 2)) for n in (1, 10, 100)]
    assert diem[0] > diem[1] > diem[2]


# ----- 5. Nhánh bị bỏ quên: V1, V2, V4 tăng điểm theo N_parent; V3 thì không -----
@pytest.mark.parametrize("Lop", [UCT, UCTLog, UCTPoly])
def test_nhanh_bo_quen_duoc_tang_diem(Lop):
    con = tao_nut(10, 5)
    p = Lop(c=1.0)
    assert p.score(tao_nut(10_000, 0), con) > p.score(tao_nut(100, 0), con)


def test_V3_khong_phu_thuoc_N_cha():
    con = tao_nut(10, 5)
    p = UCTNoLog(c=1.0)
    assert p.score(tao_nut(10_000, 0), con) == p.score(tao_nut(100, 0), con)


# ----- 6. Cắm vào MCTS: biến thể nào cũng chạy được và tổng N con = số iteration -----
@pytest.mark.parametrize("Lop", CAC_BIEN_THE)
def test_chay_trong_mcts(Lop):
    agent = MCTSAgent(Lop(c=1.0), RandomRollout(), MaxN(), iterations=300, seed=0)
    s = MNKState(3, 3, 3)
    for mv in [0, 3, 1, 4]:          # X X . / O O . / . . . -> X thắng ngay ở ô 2
        s.play(mv)
    assert agent.select_move(s) == 2
    assert sum(N for _, N, _ in agent.last_stats()["root"]) == 300