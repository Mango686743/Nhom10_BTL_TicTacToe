"""E2 (RQ2): kiểm chứng "MCTS không bao giờ thua" trên 3x3 [KTN 9.7].

Phần a (đấu): MCTS đấu đối thủ hoàn hảo (Alpha-Beta duyệt hết) và RandomAgent,
  mỗi cặp 100 ván qua arena.play_match, đổi lượt đi trước.
  Chạy:  python experiments/e2_never_lose.py --part a --out results/raw_A
  Ghi:   <out>/e2a_matches.csv

Phần b (vét cạn): với MỖI trạng thái 3x3 chưa kết thúc (4520 trạng thái), chạy MCTS
rồi so giá trị Minimax của nước được chọn với giá trị của thế cờ (góc nhìn người đang đi):
  - "lose": thế cờ chưa thua (giá trị >= 0) mà nước chọn dẫn đến thua (giá trị -1)
  - "miss": thế cờ thắng (giá trị +1) mà nước chọn chỉ còn hòa (giá trị 0)
n_lose = 0 trên mọi seed  =>  MCTS không bao giờ thua.
n_lose = n_miss = 0       =>  MCTS luôn chơi hoàn hảo.

Chạy:  python experiments/e2_never_lose.py --out results/raw_A
       (song song: mở nhiều terminal, mỗi cái một --seed-start khác nhau, kèm --seeds 1)
Ghi:   <out>/e2b_summary.csv và <out>/e2b_wrong.csv
"""
import csv
import math
import time
from pathlib import Path

from common import parse_args, all_states_3x3

from tttai.agents import solver
from tttai.agents.alphabeta import AlphaBetaAgent   
from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.random_agent import RandomAgent 
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import play_match 

def bang_gia_tri(cac_trang_thai):
    """Với mỗi trạng thái: giá trị của nó và giá trị của từng nước, theo góc nhìn người đang đi."""
    gia_tri = []
    gia_tri_nuoc = []
    for s in cac_trang_thai:
        p = s.to_move
        gia_tri.append(solver.value(s) * p)
        d = {}
        for mv in s.legal_moves():
            s.play(mv)
            d[mv] = solver.value(s) * p
            s.undo(mv)
        gia_tri_nuoc.append(d)
    return gia_tri, gia_tri_nuoc


def them_tham_so(p):
    p.add_argument("--part", choices=["a", "b"], required=True,
                   help="a = đấu qua arena; b = vét cạn 4520 trạng thái")
    p.add_argument("--games", type=int, default=100, help="phần a: số ván mỗi cặp")
    p.add_argument("--iters", type=int, nargs="+", default=None,
                   help="mặc định: phần a 100 500 1000 2000; phần b 10 ... 5000")
    p.add_argument("--seeds", type=int, default=5, help="số seed")
    p.add_argument("--seed-start", type=int, default=0, help="seed đầu tiên")
    p.add_argument("--c", type=float, default=math.sqrt(2))


def chay_phan_a(args):
    out = Path(args.out) / "e2a_matches.csv"
    if out.exists():
        out.unlink()
    doi_thu = [("perfect", lambda: AlphaBetaAgent(ordering="heuristic")),
               ("random", lambda: RandomAgent())]
    for i, iters in enumerate(args.iters):
        for j, (ten_doi_thu, tao_doi_thu) in enumerate(doi_thu):
            mcts = MCTSAgent(UCT(args.c), RandomRollout(), MaxN(), iterations=iters)
            exp_id = f"E2a_{ten_doi_thu}_{iters}"
            t0 = time.perf_counter()
            play_match(mcts, tao_doi_thu(), args.games, 3, 3, 3,
                       seed0=100_000 * (2 * i + j), out_csv=out, exp_id=exp_id,
                       config_a=f"UCT(c={args.c:.4f}),iters={iters}",
                       config_b=ten_doi_thu)
            thang = hoa = thua = 0
            with open(out, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["exp_id"] == exp_id:
                        thang += row["result_a"] == "win"
                        hoa += row["result_a"] == "draw"
                        thua += row["result_a"] == "loss"
            print(f"MCTS {iters:5d} it vs {ten_doi_thu:<8s}: thắng {thang:3d}  hòa {hoa:3d}"
                  f"  thua {thua:3d}   {time.perf_counter() - t0:.1f}s")
    print(f"Đã ghi {out}")


def chay_phan_b(args):
    cac_trang_thai = all_states_3x3()
    gia_tri, gia_tri_nuoc = bang_gia_tri(cac_trang_thai)
    n = len(cac_trang_thai)
    print(f"{n} trạng thái; đã tính giá trị bằng solver")

    hau_to = f"_s{args.seed_start}" if args.seed_start else ""
    file_tom_tat = Path(args.out) / f"e2b_summary{hau_to}.csv"
    file_sai = Path(args.out) / f"e2b_wrong{hau_to}.csv"
    with open(file_tom_tat, "w", newline="", encoding="utf-8") as f1, \
         open(file_sai, "w", newline="", encoding="utf-8") as f2:
        w1 = csv.DictWriter(f1, fieldnames=["exp_id", "c", "iterations", "seed", "n_states",
                                            "n_lose", "n_miss", "lose_rate", "time"])
        w2 = csv.DictWriter(f2, fieldnames=["iterations", "seed", "kind", "board",
                                            "chosen", "state_value", "move_value"])
        w1.writeheader()
        w2.writeheader()
        for iters in args.iters:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                t0 = time.perf_counter()
                n_lose = n_miss = 0
                for i, s in enumerate(cac_trang_thai):
                    agent = MCTSAgent(UCT(args.c), RandomRollout(), MaxN(),
                                      iterations=iters, seed=seed * 100_000 + i)
                    mv = agent.select_move(s)
                    v_nuoc = gia_tri_nuoc[i][mv]
                    if v_nuoc < gia_tri[i]:
                        kind = "lose" if v_nuoc == -1 else "miss"
                        if kind == "lose":
                            n_lose += 1
                        else:
                            n_miss += 1
                        w2.writerow({"iterations": iters, "seed": seed, "kind": kind,
                                     "board": tuple(s.board), "chosen": mv,
                                     "state_value": gia_tri[i], "move_value": v_nuoc})
                t = time.perf_counter() - t0
                w1.writerow({"exp_id": "E2b", "c": round(args.c, 4), "iterations": iters,
                             "seed": seed, "n_states": n, "n_lose": n_lose, "n_miss": n_miss,
                             "lose_rate": round(n_lose / n, 6), "time": round(t, 2)})
                f1.flush()
                print(f"iters={iters:5d} seed={seed}: thua {n_lose:4d}  lỡ thắng {n_miss:4d}"
                      f"  / {n}   {t:.1f}s")
    print(f"Đã ghi {file_tom_tat} và {file_sai}")


def main():
    args = parse_args(__doc__, them_tham_so)
    if args.part == "a":
        if args.iters is None:
            args.iters = [100, 500, 1000, 2000]
        chay_phan_a(args)
    else:
        if args.iters is None:
            args.iters = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        chay_phan_b(args)


if __name__ == "__main__":
    main()