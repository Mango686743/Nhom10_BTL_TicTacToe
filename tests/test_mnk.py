import pytest
from tttai.game.mnk import MNKState


def play_all(s, moves):
    for mv in moves:
        s.play(mv)


def test_thang_hang_ngang():
    s = MNKState(3, 3, 3)
    play_all(s, [0, 3, 1, 4, 2])     # X: 0,1,2   O: 3,4
    assert s.winner() == 1
    assert s.is_terminal()
    assert s.legal_moves() == []


def test_thang_doc():
    s = MNKState()
    play_all(s, [0, 1, 3, 2, 6])
    assert s.winner() == 1


def test_thang_cheo_chinh():
    s = MNKState()
    play_all(s, [0, 1, 4, 2, 8])
    assert s.winner() == 1


def test_thang_cheo_phu():
    s = MNKState()
    play_all(s, [2, 0, 4, 1, 6])
    assert s.winner() == 1


def test_O_thang():
    s = MNKState()
    play_all(s, [0, 2, 1, 5, 3, 8])
    assert s.winner() == -1


def test_khong_tran_dong():
    s = MNKState()
    play_all(s, [1, 0, 2, 4, 3])     # X: 1,2,3 – cuối hàng 0 nối sang đầu hàng 1
    assert s.winner() is None


def test_o_giua_chuoi():
    s = MNKState()
    play_all(s, [0, 3, 2, 4, 1])
    assert s.winner() == 1


def test_hoa():
    s = MNKState()
    play_all(s, [0, 1, 2, 4, 3, 5, 7, 6, 8])
    assert s.winner() == 0


def test_nuoc_cuoi_lap_day_va_thang():
    s = MNKState()
    play_all(s, [0, 1, 2, 3, 4, 5, 7, 6, 8])
    assert s.winner() == 1


def test_9x9_thang_mep_phai():
    s = MNKState(9, 9, 5)
    play_all(s, [4, 9, 5, 10, 6, 11, 7, 12, 8])
    assert s.winner() == 1


def test_9x9_bon_quan_chua_thang():
    s = MNKState(9, 9, 5)
    play_all(s, [0, 9, 1, 10, 2, 11, 3])
    assert s.winner() is None


def test_9x9_sau_quan_van_thang():
    s = MNKState(9, 9, 5)
    play_all(s, [0, 9, 1, 10, 3, 11, 4, 12, 5, 30, 2])
    assert s.winner() == 1


def test_di_vao_o_co_quan():
    s = MNKState()
    s.play(4)
    with pytest.raises(ValueError):
        s.play(4)


def test_di_sau_khi_ket_thuc():
    s = MNKState()
    play_all(s, [0, 3, 1, 4, 2])
    with pytest.raises(ValueError):
        s.play(5)


def test_play_roi_undo():
    s = MNKState()
    play_all(s, [0, 3, 1, 4])
    truoc = (s.board[:], s.to_move, s.last_move, s.num_moves, s.winner())
    s.play(2)                         # nước thắng
    assert s.winner() == 1
    s.undo(2)
    sau = (s.board[:], s.to_move, s.last_move, s.num_moves, s.winner())
    assert truoc == sau


def test_copy_doc_lap():
    s = MNKState()
    s.play(4)
    t = s.copy()
    t.play(0)
    assert s.board[0] == 0
    assert s.num_moves == 1


def test_dem_5478_trang_thai():
    da_thay = set()

    def duyet(s):
        khoa = tuple(s.board)
        if khoa in da_thay:
            return
        da_thay.add(khoa)
        if s.is_terminal():
            return
        for mv in s.legal_moves():
            s.play(mv)
            duyet(s)
            s.undo(mv)

    duyet(MNKState())
    assert len(da_thay) == 5478