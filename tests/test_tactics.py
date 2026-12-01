"""Test cho bộ thế cờ chiến thuật positions/tactics_9x9.json (K36)."""
import json
import os
import sys
from collections import Counter

import pytest

sys.path.insert(0, "experiments")

from make_tactics import phan_loai, xac_nhan_ab

from tttai.game.mnk import MNKState

with open("positions/tactics_9x9.json", encoding="utf-8") as f:
    BO = json.load(f)


def dung_lai(tc):
    """Đi lại dãy nước của thế cờ từ bàn trống."""
    s = MNKState(tc["m"], tc["n"], tc["k"])
    for mv in tc["moves"]:
        s.play(mv)
    return s


def test_du_20_the_co_dung_so_luong_moi_loai():
    assert len(BO) == 20
    assert Counter(tc["category"] for tc in BO) == {"win1": 7, "block1": 7, "win3": 6}
    assert len({tc["id"] for tc in BO}) == 20


def test_khong_trung_ban_co():
    assert len({tuple(dung_lai(tc).board) for tc in BO}) == 20


@pytest.mark.parametrize("tc", BO, ids=[tc["id"] for tc in BO])
def test_dung_loai_va_dap_an(tc):
    s = dung_lai(tc)
    assert not s.is_terminal()
    assert s.to_move == tc["to_move"]
    assert tc["answer"] in s.legal_moves()
    assert phan_loai(s) == (tc["category"], tc["answer"])


# Alpha-Beta độ sâu 4 mất khoảng 3 phút cho cả bộ -> chỉ chạy khi đặt biến môi trường CHAY_CHAM=1.
@pytest.mark.skipif(not os.environ.get("CHAY_CHAM"), reason="chậm; đặt CHAY_CHAM=1 để chạy")
@pytest.mark.parametrize("tc", BO, ids=[tc["id"] for tc in BO])
def test_alpha_beta_xac_nhan(tc):
    assert xac_nhan_ab(dung_lai(tc), tc["answer"]) == tc["ab_value"]