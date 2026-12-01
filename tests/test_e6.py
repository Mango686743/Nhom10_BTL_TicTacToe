"""Test cho experiments/e6_variants.py (K31)."""
import csv
import sys
from argparse import Namespace

sys.path.insert(0, "experiments")

from common import all_states_3x3
from e2_never_lose import bang_gia_tri
from e6_variants import chay_best, dem_sai, doc_c_star

from tttai.agents.selection import UCT


def test_dem_sai_trang_thai_de_khong_sai():
    # Chỉ lấy 20 trạng thái có nhiều quân nhất (gần cuối ván): MCTS 500 it phải chơi đúng hết.
    cac = sorted(all_states_3x3(), key=lambda s: -s.num_moves)[:20]
    gia_tri, gia_tri_nuoc = bang_gia_tri(cac)
    assert dem_sai(UCT, 1.4, 500, 0, cac, gia_tri, gia_tri_nuoc) == (0, 0)


def test_chay_best_chon_c_sai_it_nhat(tmp_path):
    with open(tmp_path / "e6_tune_V2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "c", "wrong_rate"])
        w.writerows([["V2", 0.1, 0.05], ["V2", 0.1, 0.07],    # trung bình 0.06
                     ["V2", 0.5, 0.02], ["V2", 0.5, 0.04],    # trung bình 0.03 <- tốt nhất
                     ["V2", 2, 0.10], ["V2", 2, 0.12]])
    chay_best(Namespace(out=str(tmp_path)))
    with open(tmp_path / "e6_best_c.csv", newline="", encoding="utf-8") as f:
        dong = list(csv.DictReader(f))
    assert len(dong) == 1
    assert dong[0]["variant"] == "V2"
    assert float(dong[0]["c_star"]) == 0.5




def test_doc_c_star(tmp_path):
    (tmp_path / "e6_best_c.csv").write_text(
        "variant,c_star,mean_wrong_rate,n_runs\nV1,0.5,0.008,6\nV4,0.25,0.007,6\n",
        encoding="utf-8")
    assert doc_c_star(tmp_path) == {"V1": 0.5, "V4": 0.25}