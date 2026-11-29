"""Test cho analysis/make_tables.py (K27)."""
import sys

import pytest

sys.path.insert(0, "analysis")
import make_tables


def test_so_co_dau_phay():
    assert make_tables.so(549946) == "549,946"
    assert make_tables.so(26.4) == "26"


def test_bang_1_bao_loi_khi_gia_tri_lech(tmp_path):
    dong = "exp_id,board,position_id,depth,algo,value,nodes,time\n"
    dong += "E1,9x9,0,1,minimax,5,10,0.1\n"
    dong += "E1,9x9,0,1,ab_natural,7,8,0.1\n"
    (tmp_path / "e1_nodes.csv").write_text(dong, encoding="utf-8")
    with pytest.raises(ValueError):
        make_tables.bang_1(tmp_path, tmp_path)