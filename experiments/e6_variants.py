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


Phần curve (K34a+b): mỗi biến thể dùng c* của nó (đọc từ e6_best_c.csv), đếm nước sai
  trên 4520 trạng thái 3x3 theo iteration {10 ... 5000}, trên bộ seed ĐÁNH GIÁ (2000-2002).
  Chạy:  python experiments/e6_variants.py --part curve --out results/raw_A --variants V3
  Ghi:   <out>/e6_curve_<biến thể>.csv

Phần match9 (K34c): V2, V3, V4 (c*) đấu V1 (c*) trên 9x9 k=5, 1000 iteration, 100 ván,
  khai cuộc ngẫu nhiên cân bằng, đổi lượt.
  Chạy:  python experiments/e6_variants.py --part match9 --out results/raw_A --variants V2
  Ghi:   <out>/e6_match9_<biến thể>.csv
"""
import csv
import glob
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from common import parse_args, all_states_3x3, wilson
from e2_never_lose import bang_gia_tri

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT, UCTLog, UCTNoLog, UCTPoly
from tttai.arena import play_match    

BIEN_THE = {"V1": UCT, "V2": UCTLog, "V3": UCTNoLog, "V4": UCTPoly}
LUOI_C = [0.05, 0.1, 0.25, 0.5, 1, 2, 4]
SEED_TINH_CHINH = [1000, 1001, 1002]
SEED_DANH_GIA = [2000, 2001, 2002]  


def them_tham_so(p):
    p.add_argument("--part", choices=["tune", "best", "curve", "match9"], required=True)
    p.add_argument("--variants", nargs="+", default=None, choices=list(BIEN_THE),
                   help="mặc định: V1-V4 (match9: V2-V4)")
    p.add_argument("--iters", type=int, nargs="+", default=None,
                   help="mặc định: tune 100 300; curve 10 ... 5000; match9 1000")
    p.add_argument("--games", type=int, default=100, help="match9: số ván mỗi cặp")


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


def doc_c_star(out):
    """Đọc e6_best_c.csv (kết quả K31) thành dict {"V1": 0.5, ...}."""
    with open(Path(out) / "e6_best_c.csv", newline="", encoding="utf-8") as f:
        return {r["variant"]: float(r["c_star"]) for r in csv.DictReader(f)}


def chay_curve(args):
    c_star = doc_c_star(args.out)
    cac_trang_thai = all_states_3x3()
    gia_tri, gia_tri_nuoc = bang_gia_tri(cac_trang_thai)
    n = len(cac_trang_thai)
    for ten in args.variants:
        c = c_star[ten]
        file_out = Path(args.out) / f"e6_curve_{ten}.csv"
        with open(file_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["exp_id", "variant", "c", "iterations", "seed",
                                              "n_states", "n_lose", "n_miss", "wrong_rate",
                                              "time"])
            w.writeheader()
            for iters in args.iters:
                for seed in SEED_DANH_GIA:
                    t0 = time.perf_counter()
                    n_lose, n_miss = dem_sai(BIEN_THE[ten], c, iters, seed,
                                             cac_trang_thai, gia_tri, gia_tri_nuoc)
                    t = time.perf_counter() - t0
                    w.writerow({"exp_id": "E6curve", "variant": ten, "c": c,
                                "iterations": iters, "seed": seed, "n_states": n,
                                "n_lose": n_lose, "n_miss": n_miss,
                                "wrong_rate": round((n_lose + n_miss) / n, 6),
                                "time": round(t, 2)})
                    f.flush()
                    print(f"{ten} c={c} iters={iters:5d} seed={seed}: thua {n_lose:4d}"
                          f"  lỡ thắng {n_miss:4d}  / {n}   {t:.1f}s")
        print(f"Đã ghi {file_out}")


def chay_match9(args):
    c_star = doc_c_star(args.out)
    iters = args.iters[0]
    for ten in args.variants:
        file_out = Path(args.out) / f"e6_match9_{ten}.csv"
        if file_out.exists():
            file_out.unlink()
        bien_the = MCTSAgent(BIEN_THE[ten](c_star[ten]), RandomRollout(), MaxN(),
                             iterations=iters)
        goc = MCTSAgent(UCT(c_star["V1"]), RandomRollout(), MaxN(), iterations=iters)
        t0 = time.perf_counter()
        play_match(bien_the, goc, args.games, 9, 9, 5,
                   seed0=2_000_000 + 10_000 * int(ten[1]), out_csv=file_out,
                   exp_id=f"E6match9_{ten}",
                   config_a=f"{ten}(c={c_star[ten]}),iters={iters}",
                   config_b=f"V1(c={c_star['V1']}),iters={iters}",
                   random_open=True)
        dem = {"win": 0, "draw": 0, "loss": 0}
        with open(file_out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dem[r["result_a"]] += 1
        diem = (dem["win"] + 0.5 * dem["draw"]) / args.games
        thap, cao = wilson(diem, args.games)
        print(f"{ten} vs V1: thắng {dem['win']}  hòa {dem['draw']}  thua {dem['loss']}"
              f"   điểm {diem:.2f} [{thap:.2f}; {cao:.2f}]   {time.perf_counter() - t0:.0f}s")
        print(f"Đã ghi {file_out}")


def main():
    args = parse_args(__doc__, them_tham_so)
    if args.variants is None:
        args.variants = ["V2", "V3", "V4"] if args.part == "match9" else list(BIEN_THE)
    if args.iters is None:
        args.iters = {"tune": [100, 300],
                      "curve": [10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
                      "match9": [1000]}.get(args.part)
    if args.part == "tune":
        chay_tune(args)
    elif args.part == "best":
        chay_best(args)
    elif args.part == "curve":
        chay_curve(args)
    else:
        chay_match9(args)


if __name__ == "__main__":
    main()