"""Công cụ dùng chung cho các script thí nghiệm E0-E7."""
import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")

from tttai.game.mnk import MNKState
from tttai.agents.evaluation import candidate_moves


def parse_args(mo_ta, them_tham_so=None):
    """Đọc tham số dòng lệnh chung. Mọi script đều có --out (thư mục ghi CSV) [D2]."""
    p = argparse.ArgumentParser(description=mo_ta)
    p.add_argument("--out", default="results/raw_A",
                   help="thư mục ghi CSV, vd results/raw_A hoặc results/raw_B")
    if them_tham_so is not None:
        them_tham_so(p)
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    return args


def all_states_3x3():
    """Mọi trạng thái 3x3 CHƯA kết thúc đạt được từ bàn trống (2423 lượt X + 2097 lượt O)."""
    da_thay = set()
    ket_qua = []

    def duyet(s):
        khoa = tuple(s.board)
        if khoa in da_thay:
            return
        da_thay.add(khoa)
        if s.is_terminal():
            return
        ket_qua.append(s.copy())
        for mv in s.legal_moves():
            s.play(mv)
            duyet(s)
            s.undo(mv)

    duyet(MNKState())
    return ket_qua


def midgame_positions(so_the_co, seed0=0, m=9, n=9, k=5, so_nuoc=(6, 12)):
    """Các thế cờ trung cuộc 9x9: đi ngẫu nhiên 6-12 nước gần nhau, bỏ thế đã kết thúc."""
    ket_qua = []
    seed = seed0
    while len(ket_qua) < so_the_co:
        rng = random.Random(seed)
        seed += 1
        s = MNKState(m, n, k)
        muc_tieu = rng.randint(*so_nuoc)
        while s.num_moves < muc_tieu and not s.is_terminal():
            s.play(rng.choice(candidate_moves(s, 1)))
        if not s.is_terminal():
            ket_qua.append(s)
    return ket_qua


def wilson(p, n, z=1.96):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ p trên n lần thử [KTN 5.5]."""
    if n == 0:
        return 0.0, 1.0
    tam = (p + z * z / (2 * n)) / (1 + z * z / n)
    nua = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, tam - nua), min(1.0, tam + nua)