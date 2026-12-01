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




def test_cau_hinh_doc_chuoi_cua_B():
    assert make_tables.cau_hinh("c=0.5;iters=100;rollout=random") == \
        {"c": "0.5", "iters": "100", "rollout": "random"}


def test_wdl_dem_dung():
    rows = [{"result_a": k} for k in ["win", "win", "draw", "loss"]]
    assert make_tables.wdl(rows) == (2, 1, 1)


def test_diem_ci_hoa_tinh_nua_diem():
    # 2 thắng + 1 hòa + 2 thua -> điểm (2 + 0.5) / 5 = 0.50
    assert make_tables.diem_ci(2, 1, 2).startswith("0.50 [")