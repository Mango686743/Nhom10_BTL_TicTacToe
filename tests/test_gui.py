"""Test phần logic của gui.py (K51) – không mở cửa sổ."""
import pytest

tk = pytest.importorskip("tkinter")              # máy không có tkinter thì bỏ qua

from tttai.agents.uctvp import MCTSAgentVP
from tttai.ui.gui import LOAI_AI, Van, mau_theo_N, tao_ai


def test_mau_theo_N():
    assert mau_theo_N(0, 100) == "#ffffff"       # không lượt thăm -> trắng
    assert mau_theo_N(100, 100) == "#257de0"     # nhiều nhất -> xanh đậm
    assert mau_theo_N(5, 0) == "#ffffff"         # chưa có MCTS -> không chia cho 0


@pytest.mark.parametrize("loai", LOAI_AI)
@pytest.mark.parametrize("m", [3, 9])
def test_ai_danh_nuoc_hop_le(loai, m):
    n, k = (3, 3) if m == 3 else (9, 5)
    van = Van(m, n, k, tao_ai(loai, 200, 1, 1.4, m), nguoi=-1)   # AI cầm X, đi trước
    mv, _ = van.may_di()
    assert van.state.board[mv] == 1
    assert van.den_luot_nguoi()


def test_nguoi_khong_danh_duoc_o_da_co_quan():
    van = Van(3, 3, 3, tao_ai("Ngẫu nhiên", 0, 0, 1.4, 3), nguoi=1)
    assert van.nguoi_di(4)
    assert not van.nguoi_di(0)                   # chưa đến lượt người
    van.may_di()
    assert not van.nguoi_di(4)                   # ô 4 đã có quân


def test_mcts_ghi_bang_goc_va_chon_nuoc_N_lon_nhat():
    van = Van(3, 3, 3, tao_ai(LOAI_AI[0], 500, 0, 1.4, 3), nguoi=-1)
    mv, _ = van.may_di()
    assert sum(N for N, _ in van.bang_goc.values()) == 500
    assert van.bang_goc[mv][0] == max(N for N, _ in van.bang_goc.values())




def test_uctp_dung_cau_hinh_E7():
    ai = tao_ai("MCTS + prior (UCT+P)", 300, 0, 1.4, 9)
    assert isinstance(ai, MCTSAgentVP)
    assert ai.selection.use_variance is False    # UCT+P: chỉ tiên nghiệm, không phương sai
    assert ai.selection.lam == 2.0
    assert ai.selection.c == 0.25                # bỏ qua c trên giao diện, dùng c đã tinh chỉnh