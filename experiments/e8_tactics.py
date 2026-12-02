"""e8_tactics.py – E8: bộ thế cờ chiến thuật (K36) + kiểm tra chiến thuật trong cây + bàn 5x5 (RQ8, Bảng IX).

Ba phần, chạy độc lập (mỗi phần tự ghi CSV; chạy lại thì phần đã xong được bỏ qua):
  --positions  Mỗi cấu hình chọn nước ở 20 thế cờ chiến thuật 9x9 của A (positions/tactics_9x9.json:
               7 "thắng ngay", 7 "chặn ngay", 6 "thắng sau 3 nước"), 500 và 2000 iteration, 5 seed.
               Cấu hình: UCT và UCT+P (tham số đã tinh chỉnh ở E7, đọc từ e7_tuned.json), cùng hai cấu hình đó
               có thêm kiểm tra chiến thuật (tactical.py); Alpha-Beta độ sâu 2, 3 làm mốc (tất định, 1 lần).
               -> results/raw/e8_tactics.csv (mỗi dòng = một lần chọn nước)                        (khoảng 2–5 phút)
  --h2h        Đấu ván thật 9x9 với Alpha-Beta độ sâu 3: MCTS chiến thuật + UCT+P ở 2 000 và 10 000 it,
               UCT+P thường ở 10 000 it; 20 ván mỗi ô, đổi lượt, khai cuộc cân bằng.
               -> results/raw/e8/ + results/raw/e8.csv                                              (khoảng 5–10 phút)
  --board5     Bàn nhỏ nhất cho 5 quân (5x5): MCTS 5 000 it đấu MCTS 500 it, 20 ván. Nếu gần như toàn hòa thì
               5x5 không phân biệt được cấu hình -> lý do dùng 9x9 cho E3–E7.
               -> results/raw/e8_5x5/ + results/raw/e8_5x5.csv                                      (khoảng 1 phút)
Không có cờ nào = chạy cả ba. Chạy khói trước: thêm --smoke.
"""
import argparse
import csv
import json
import time
from functools import partial
from multiprocessing import Pool

from exp_common import (ROOT, default_workers, describe_mcts, load_config, make_mcts, match_cells,
                        merge_parts, print_summary_by_config, run_cells)

from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.agents.evaluation import evaluate
from tttai.agents.final_move import MaxN
from tttai.agents.rollout import RandomRollout
from tttai.agents.tactical import TacticalMCTSAgent
from tttai.agents.uctvp import UCTVP, MCTSAgentVP
from tttai.game.mnk import MNKState

CFG_PATH = ROOT / "experiments/configs/e8.json"
TUNED = json.load(open(ROOT / "experiments/configs/e7_tuned.json"))
TAU = TUNED["tau"]
P_UCT, P_UCTP = TUNED["configs"]["UCT"], TUNED["configs"]["UCT+P"]


# ======================================================================
#  Dựng tác tử (hàm cấp module -> gửi được sang tiến trình con)
# ======================================================================
def make_agent(name, iterations=None, seed=0):
    """name ∈ {UCT, UCT+P, tactics+UCT, tactics+UCT+P}: tham số UCT/UCT+P lấy từ e7_tuned.json."""
    p = P_UCTP if name.endswith("UCT+P") else P_UCT
    sel = UCTVP(p["c"], False, p["lam"], TAU)               # var=False: UCT (lam=0) hoặc UCT+P (lam>0)
    cls = TacticalMCTSAgent if name.startswith("tactics") else MCTSAgentVP
    return cls(sel, RandomRollout(), MaxN(), iterations=iterations, seed=seed)


def make_ab(depth, seed=0):
    return AlphaBetaAgent(depth=depth, evaluate=evaluate, ordering="eval", radius=1, seed=seed)


def describe(name, iterations):
    p = P_UCTP if name.endswith("UCT+P") else P_UCT
    return f"{name};c={p['c']};lam={p['lam']};tau={TAU:.4g};iters={iterations}"


# ======================================================================
#  1) Bộ thế cờ chiến thuật
# ======================================================================
def load_positions(cfg):
    out = []
    for p in json.load(open(ROOT / cfg["positions_file"])):
        s = MNKState(p["m"], p["n"], p["k"])
        for mv in p["moves"]:
            s.play(mv)
        assert s.to_move == p["to_move"], p["id"]
        out.append((p, s))
    return out


def _solve_task(task):
    kind, name, it, seed, positions = task
    rows = []
    for p, s in positions:
        agent = make_ab(int(name[-1]), seed) if kind == "ab" else make_agent(name, it, seed)
        t0 = time.perf_counter()
        mv = agent.select_move(s)
        rows.append({"config": name, "iters": it if kind == "mcts" else "", "seed": seed, "id": p["id"],
                     "category": p["category"], "chosen": mv, "answer": p["answer"],
                     "correct": int(mv == p["answer"]), "time": round(time.perf_counter() - t0, 4)})
    return rows


def run_positions(cfg, workers):
    out = ROOT / f"results/raw/{cfg['exp_id']}_tactics.csv"
    if out.exists():
        print(f"  Đã có {out} – bỏ qua (xoá file nếu muốn chạy lại).")
        return out
    pc, positions = cfg["positions"], load_positions(cfg)
    tasks = [("mcts", n, it, sd, positions) for n in ("UCT", "UCT+P", "tactics+UCT", "tactics+UCT+P")
             for it in pc["iterations"] for sd in pc["seeds"]]
    tasks += [("ab", f"Alpha-Beta d={d}", "", 0, positions) for d in pc["ab_depths"]]
    print(f"  {len(positions)} thế cờ x {len(tasks)} task, {workers} tiến trình...", flush=True)
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_solve_task, tasks):
            rows += r
    rows.sort(key=lambda r: (r["config"], str(r["iters"]), r["seed"], r["id"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {out} ({len(rows)} dòng)")
    return out


def print_positions(path):
    from collections import defaultdict
    acc = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(path)):
        for key in ((r["config"], r["iters"], r["category"]), (r["config"], r["iters"], "all")):
            acc[key][0] += int(r["correct"])
            acc[key][1] += 1
    rows = sorted({(c, i) for c, i, _ in acc}, key=lambda x: (x[0], x[1]))
    print(f"\n  {'cấu hình':22s} {'iter':>6s} {'thắng ngay':>11s} {'chặn ngay':>10s} {'thắng 3 nước':>13s} {'tổng':>10s}")
    for c, i in rows:
        cells = [f"{acc[(c, i, k)][0]}/{acc[(c, i, k)][1]}" for k in ("win1", "block1", "win3", "all")]
        print(f"  {c:22s} {i:>6s} {cells[0]:>11s} {cells[1]:>10s} {cells[2]:>13s} {cells[3]:>10s}")


# ======================================================================
#  2) Đấu Alpha-Beta độ sâu 3 – 3) bàn 5x5
# ======================================================================
def run_h2h(cfg, workers):
    h = cfg["h2h"]
    part_dir = ROOT / f"results/raw/{cfg['exp_id']}"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells, parts = [], {}
    for name, it in h["cells"]:
        label = f"{name} it={it} vs AB-d{h['ab_depth']}"
        cl = match_cells(label, part_dir, h["games"], h["chunk"], h["seed0"], [9, 9, 5], True, cfg["exp_id"],
                         partial(make_agent, name, it), partial(make_ab, h["ab_depth"]),
                         describe(name, it), f"alphabeta;depth={h['ab_depth']};ordering=eval;radius=1")
        cells += cl
        parts[label] = [x["part"] for x in cl]
    cells.sort(key=lambda x: -int(x["config_a"].split("iters=")[1]))
    run_cells(cells, workers)
    merge_parts(part_dir, ROOT / f"results/raw/{cfg['exp_id']}.csv")
    print("\n  TỔNG KẾT (A = MCTS, B = Alpha-Beta):")
    print_summary_by_config(parts)


def run_board5(cfg, workers):
    b = cfg["board5"]
    part_dir = ROOT / f"results/raw/{cfg['exp_id']}_5x5"
    part_dir.mkdir(parents=True, exist_ok=True)
    label = f"5x5 MCTS {b['strong']} vs {b['weak']} it"
    cl = match_cells(label, part_dir, b["games"], b["chunk"], b["seed0"], b["board"], True, cfg["exp_id"] + "_5x5",
                     partial(make_mcts, b["c"], iterations=b["strong"]), partial(make_mcts, b["c"], iterations=b["weak"]),
                     describe_mcts(b["c"], iterations=b["strong"]), describe_mcts(b["c"], iterations=b["weak"]))
    run_cells(cl, workers)
    merge_parts(part_dir, ROOT / f"results/raw/{cfg['exp_id']}_5x5.csv")
    print("\n  TỔNG KẾT 5x5 (A = MCTS mạnh, B = MCTS yếu):")
    print_summary_by_config({label: [x["part"] for x in cl]})


def main():
    ap = argparse.ArgumentParser()
    for flag in ("--positions", "--h2h", "--board5", "--smoke"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(CFG_PATH)
    if args.smoke:
        cfg["exp_id"] += "_smoke"
        cfg["positions"].update(iterations=[50], seeds=[0], ab_depths=[2])
        cfg["h2h"].update(games=2, cells=[["tactics+UCT+P", 50]], ab_depth=1)
        cfg["board5"].update(strong=100, weak=20, games=2)
    workers = args.workers or cfg["workers"] or default_workers()
    run_all = not (args.positions or args.h2h or args.board5)
    if args.positions or run_all:
        print("=" * 72 + "\nE8 – bộ thế cờ chiến thuật 9x9")
        print_positions(run_positions(cfg, workers))
    if args.h2h or run_all:
        print("=" * 72 + "\nE8 – đấu Alpha-Beta")
        run_h2h(cfg, workers)
    if args.board5 or run_all:
        print("=" * 72 + "\nE8 – bàn 5x5")
        run_board5(cfg, workers)


if __name__ == "__main__":
    main()
