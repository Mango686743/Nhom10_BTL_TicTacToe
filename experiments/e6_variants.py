"""E6 (RQ6): so sánh bốn công thức chọn nút V1-V4 [LT B2].

Phần tune (K31): tinh chỉnh c cho từng biến thể trên bộ seed TINH CHỈNH (1000, 1001, 1002).
  Với mỗi (biến thể, c, iteration, seed): chạy MCTS trên cả 4520 trạng thái 3x3
  như E2b, đếm số nước chọn sai (lose + miss).
  Chạy:  python experiments/e6_variants.py --part tune --out results/raw_A
         (song song: mỗi terminal một biến thể, vd --variants V3)
  Ghi:   <out>/e6_tune_<biến thể>.csv

Phần best (K31): đọc các file e6_tune_*.csv, chọn c* có tỷ lệ sai trung bình nhỏ nhất.
  Chạy:  python experiments/e6_variants.py --part best --out results/raw_A
  Ghi:   <out>/e6_best_c.csv
"""
import csv
import glob
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from common import parse_args, all_states_3x3
from e2_never_lose import bang_gia_tri

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT, UCTLog, UCTNoLog, UCTPoly

BIEN_THE = {"V1": UCT, "V2": UCTLog, "V3": UCTNoLog, "V4": UCTPoly}
LUOI_C = [0.05, 0.1, 0.25, 0.5, 1, 2, 4]
SEED_TINH_CHINH = [1000, 1001, 1002]


def them_tham_so(p):
    p.add_argument("--part", choices=["tune", "best"], required=True)
    p.add_argument("--variants", nargs="+", default=list(BIEN_THE), choices=list(BIEN_THE))
    p.add_argument("--iters", type=int, nargs="+", default=[100, 300])


def dem_sai(Lop, c, iters, seed, cac_trang_thai, gia_tri, gia_tri_nuoc):
    """Chạy MCTS (công thức Lop, hằng số c) trên mọi trạng thái; trả về (n_lose, n_miss)."""
    n_lose = n_miss = 0
    for i, s in enumerate(cac_trang_thai):
        agent = MCTSAgent(Lop(c), RandomRollout(), MaxN(),
                          iterations=iters, seed=seed * 100_000 + i)
        v_nuoc = gia_tri_nuoc[i][agent.select_move(s)]
        if v_nuoc < gia_tri[i]:
            if v_nuoc == -1:
                n_lose += 1
            else:
                n_miss += 1
    return n_lose, n_miss


def chay_tune(args):
    cac_trang_thai = all_states_3x3()
    gia_tri, gia_tri_nuoc = bang_gia_tri(cac_trang_thai)
    n = len(cac_trang_thai)
    for ten in args.variants:
        file_out = Path(args.out) / f"e6_tune_{ten}.csv"
        with open(file_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["exp_id", "variant", "c", "iterations", "seed",
                                              "n_states", "n_lose", "n_miss", "wrong_rate",
                                              "time"])
            w.writeheader()
            for c in LUOI_C:
                for iters in args.iters:
                    for seed in SEED_TINH_CHINH:
                        t0 = time.perf_counter()
                        n_lose, n_miss = dem_sai(BIEN_THE[ten], c, iters, seed,
                                                 cac_trang_thai, gia_tri, gia_tri_nuoc)
                        t = time.perf_counter() - t0
                        w.writerow({"exp_id": "E6tune", "variant": ten, "c": c,
                                    "iterations": iters, "seed": seed, "n_states": n,
                                    "n_lose": n_lose, "n_miss": n_miss,
                                    "wrong_rate": round((n_lose + n_miss) / n, 6),
                                    "time": round(t, 2)})
                        f.flush()
                        print(f"{ten} c={c:<5} iters={iters:4d} seed={seed}: "
                              f"sai {n_lose + n_miss:4d} / {n}   {t:.1f}s")
        print(f"Đã ghi {file_out}")


def chay_best(args):
    ty_le = defaultdict(list)          # (biến thể, c) -> các tỷ lệ sai
    for f in sorted(glob.glob(str(Path(args.out) / "e6_tune_*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                ty_le[(r["variant"], float(r["c"]))].append(float(r["wrong_rate"]))

    file_out = Path(args.out) / "e6_best_c.csv"
    with open(file_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "c_star", "mean_wrong_rate", "n_runs"])
        w.writeheader()
        for ten in BIEN_THE:
            cac_c = [c for (v, c) in ty_le if v == ten]
            if not cac_c:
                print(f"{ten}: chưa có dữ liệu, bỏ qua")
                continue
            print(f"{ten}: " + "  ".join(f"c={c}: {mean(ty_le[(ten, c)]):.4f}"
                                         for c in sorted(cac_c)))
            c_tot = min(sorted(cac_c), key=lambda c: mean(ty_le[(ten, c)]))
            w.writerow({"variant": ten, "c_star": c_tot,
                        "mean_wrong_rate": round(mean(ty_le[(ten, c_tot)]), 6),
                        "n_runs": len(ty_le[(ten, c_tot)])})
            print(f"   -> c* = {c_tot}")
    print(f"Đã ghi {file_out}")


def main():
    args = parse_args(__doc__, them_tham_so)
    if args.part == "tune":
        chay_tune(args)
    else:
        chay_best(args)


if __name__ == "__main__":
    main()