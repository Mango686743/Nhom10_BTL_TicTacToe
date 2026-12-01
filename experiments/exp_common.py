"""exp_common.py – Phần dùng chung cho các script thí nghiệm E3–E7 (viết một lần, dùng lại).

Hai loại thí nghiệm:
 (1) ĐẤU VÁN (9x9): mỗi "ô" = một cặp đấu với một cấu hình. Mỗi ô có thể chia thành nhiều ĐOẠN
     (chunk) ván để chạy song song nhiều hơn. Mỗi đoạn ghi một file CSV riêng trong results/raw/<exp>/
     -> không bao giờ hai tiến trình cùng ghi một file; đoạn đã đủ ván thì BỎ QUA (máy tắt -> chạy lại là chạy tiếp);
     merge_parts() gộp thành results/raw/<exp>.csv.
 (2) TỶ LỆ CHỌN SAI (3x3) [LT 6.4, E2b]: chạy MCTS ở MỌI trạng thái chưa kết thúc của 3x3 (4 520 trạng thái)
     và đếm số trạng thái mà nước được chọn KHÔNG giữ giá trị minimax (không thuộc solver.optimal_moves).
     Dùng cho phần 3x3 của E3 (theo c), E4 (max-N vs max-W/N), E5 (rollout ngẫu nhiên vs heuristic).
"""
import csv
import json
import os
import random
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from tttai.agents.final_move import MaxN, MaxWN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import HeuristicRollout, RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import COLUMNS, play_match
from tttai.game.mnk import MNKState

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return json.load(f)


def default_workers(time_based=False):
    """Số tiến trình mặc định: chừa 2 nhân cho máy. Thí nghiệm CÙNG THỜI GIAN thì giới hạn ở một nửa số luồng
    (xấp xỉ số nhân vật lý) – chạy quá nhiều tiến trình thì mỗi tiến trình được ít CPU hơn -> ít iteration hơn
    trong cùng 0.5 giây -> số liệu sai."""
    n = os.cpu_count() or 2
    return max(1, n // 2) if time_based else max(1, n - 2)


# ======================================================================
#  Dựng tác tử
# ======================================================================
def make_mcts(c, iterations=None, time_limit=None, rollout="random", final="maxN", seed=0):
    ro = RandomRollout() if rollout == "random" else HeuristicRollout(epsilon=0.1, radius=1)
    fm = MaxN() if final == "maxN" else MaxWN()
    return MCTSAgent(UCT(c), ro, fm, iterations=iterations, time_limit=time_limit, seed=seed)


def make_vp(c, use_variance, lam, tau, iterations=None, time_limit=None, seed=0):
    """MCTS dùng UCT-VP (K33) với rollout ngẫu nhiên, max-N. Cấu hình 'UCT' = use_variance=False, lam=0."""
    from tttai.agents.uctvp import UCTVP, MCTSAgentVP
    return MCTSAgentVP(UCTVP(c, use_variance, lam, tau), RandomRollout(), MaxN(),
                       iterations=iterations, time_limit=time_limit, seed=seed)


def describe_vp(name, c, use_variance, lam, tau, iterations=None, time_limit=None):
    budget = f"iters={iterations}" if iterations is not None else f"time={time_limit}"
    return f"{name};c={c};var={int(use_variance)};lam={lam};tau={tau:.4g};{budget}"


def make_opponent(cfg_opp, seed=0):
    """Đối thủ cố định theo cfg_opp["type"]:
      "alphabeta": Alpha-Beta của A [LT 6.1]  -> !!! hàm khởi tạo của A khác thì chỉ sửa chỗ này !!!
      "mcts"     : MCTS tham chiếu cố định (đối thủ đã chốt sau pilot E3)."""
    if cfg_opp["type"] == "alphabeta":
        from tttai.agents.alphabeta import AlphaBetaAgent
        return AlphaBetaAgent(depth=cfg_opp["depth"], ordering=cfg_opp["ordering"])
    if cfg_opp["type"] == "mcts":
        return make_mcts(cfg_opp["c"], iterations=cfg_opp["iterations"], rollout="random", final="maxN")
    raise ValueError(f"Không biết loại đối thủ: {cfg_opp['type']}")


def describe_opponent(cfg_opp):
    if cfg_opp["type"] == "alphabeta":
        return f"alphabeta;depth={cfg_opp['depth']};ordering={cfg_opp['ordering']}"
    return f"mcts;c={cfg_opp['c']};iters={cfg_opp['iterations']};rollout=random;final=maxN"


def describe_mcts(c, iterations=None, time_limit=None, rollout="random", final="maxN"):
    budget = f"iters={iterations}" if iterations is not None else f"time={time_limit}"
    return f"c={c};{budget};rollout={rollout};final={final}"


# ======================================================================
#  (1) Đấu ván song song
# ======================================================================
def match_cells(label, part_dir, games, chunk, seed0, board, random_open, exp_id,
                make_a, make_b, config_a, config_b):
    """Chia một ô `games` ván thành các đoạn `chunk` ván (chunk chẵn -> mỗi khai cuộc vẫn chơi đủ 2 lần đổi màu).
    Đoạn j dùng seed0 + j*chunk -> seed các ván không trùng nhau giữa các đoạn."""
    assert chunk % 2 == 0, "chunk phải chẵn để mỗi khai cuộc được chơi 2 lần đổi màu"
    cells = []
    for j in range(0, games, chunk):
        g = min(chunk, games - j)
        cells.append({
            "label": f"{label} ván {j:03d}-{j + g - 1:03d}",
            "part": str(Path(part_dir) / f"{label.replace(' ', '').replace('=', '')}_g{j:03d}.csv"),
            "games": g, "seed0": seed0 + j, "board": board, "random_open": random_open, "exp_id": exp_id,
            "make_a": make_a, "make_b": make_b, "config_a": config_a, "config_b": config_b,
        })
    return cells


def count_rows(path):
    path = Path(path)
    if not path.exists():
        return 0
    with open(path) as f:
        return max(0, sum(1 for _ in f) - 1)          # trừ dòng tiêu đề


def _run_match_cell(cell):
    part = Path(cell["part"])
    if count_rows(part) >= cell["games"]:
        return cell["label"], None, "đã có, bỏ qua"
    if part.exists():
        part.unlink()                                  # đoạn chạy dở lần trước -> chạy lại từ đầu cho sạch
    t0 = time.time()
    m, n, k = cell["board"]
    play_match(cell["make_a"](), cell["make_b"](), games=cell["games"], m=m, n=n, k=k,
               seed0=cell["seed0"], out_csv=part, exp_id=cell["exp_id"],
               config_a=cell["config_a"], config_b=cell["config_b"], random_open=cell["random_open"])
    return cell["label"], summarize([part]), f"{time.time() - t0:.0f}s"


def summarize(paths):
    """W/D/L, tỷ lệ điểm (W + 0.5D)/n của bên A, và iteration/giây trung bình của A, B."""
    res, na, ta, nb, tb = [], 0, 0.0, 0, 0.0
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                res.append(r["result_a"])
                na += int(r["nodes_a"]); ta += float(r["time_a"])
                nb += int(r["nodes_b"]); tb += float(r["time_b"])
    w, d, l = res.count("win"), res.count("draw"), res.count("loss")
    n = len(res)
    return {"W": w, "D": d, "L": l, "n": n, "score": (w + 0.5 * d) / n if n else float("nan"),
            "ips_a": na / ta if ta else float("nan"), "ips_b": nb / tb if tb else float("nan")}


def run_cells(cells, workers):
    """Chạy các đoạn song song, in một dòng mỗi khi xong một đoạn."""
    workers = workers or default_workers()
    print(f"Chạy {len(cells)} đoạn với {workers} tiến trình song song...", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for label, s, info in pool.imap_unordered(_run_match_cell, cells):
            if s is None:
                print(f"  [{label}] {info}", flush=True)
            else:
                print(f"  [{label}] W/D/L = {s['W']}/{s['D']}/{s['L']}  điểm A = {s['score']:.2f}  ({info})",
                      flush=True)
    print(f"Xong sau {(time.time() - t0) / 60:.1f} phút.")


def merge_parts(part_dir, out_csv):
    parts = sorted(Path(part_dir).glob("*.csv"))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        total = 0
        for p in parts:
            with open(p) as g:
                for row in csv.DictReader(g):
                    w.writerow(row)
                    total += 1
    print(f"Đã gộp {len(parts)} file -> {out_csv} ({total} ván)")


def print_summary_by_config(parts_by_label):
    """In bảng tổng kết mỗi ô (gộp các đoạn): W/D/L, điểm A, iteration/giây của A và B."""
    print(f"\n  {'ô':38s} {'W/D/L':>11s} {'điểm A':>7s} {'it/s A':>9s} {'it/s B':>9s}")
    for label, paths in parts_by_label.items():
        paths = [p for p in paths if Path(p).exists()]
        if not paths:
            continue
        s = summarize(paths)
        print(f"  {label:38s} {s['W']:>3d}/{s['D']:>3d}/{s['L']:>3d} {s['score']:7.2f} "
              f"{s['ips_a']:9,.0f} {s['ips_b']:9,.0f}")


# ======================================================================
#  (2) Tỷ lệ chọn sai trên mọi trạng thái 3x3 [LT 6.4, E2b]
# ======================================================================
ERR_COLUMNS = ["exp_id", "variant", "iters", "seed", "n_states", "n_wrong", "error_rate",
               "n_wrong_maxWN", "n_differ"]


def all_states_3x3():
    """Mọi trạng thái 3x3 CHƯA kết thúc, đến được từ bàn trống (không trùng). Mong đợi 4 520 (2 423 X đi, 2 097 O đi)."""
    seen, stack = {}, [MNKState(3, 3, 3)]
    while stack:
        s = stack.pop()
        key = tuple(s.board)
        if key in seen or s.is_terminal():
            continue
        seen[key] = s
        for mv in s.legal_moves():
            child = s.copy()
            child.play(mv)
            stack.append(child)
    return [seen[k] for k in sorted(seen)]          # sắp xếp -> thứ tự cố định, tái lập được


def optimal_moves_3x3(state):
    """Bộ giải hoàn hảo của A [LT 3.4.3]. !!! Nếu A đặt tên/giao diện khác thì chỉ sửa chỗ này !!!"""
    from tttai.agents.solver import optimal_moves
    return optimal_moves(state)


def _pick_from_table(table, rule, rng):
    """table: [(move, N, W), ...] ở gốc. Chọn theo max-N hoặc max-W/N, phá hòa ngẫu nhiên."""
    if rule == "maxN":
        best = max(N for _, N, _ in table)
        return rng.choice([m for m, N, _ in table if N == best])
    vis = [(m, N, W) for m, N, W in table if N > 0]
    best = max(W / N for _, N, W in vis)
    return rng.choice([m for m, N, W in vis if W / N == best])


def _run_error_task(task):
    """Một task = (variant, iters, seed): chạy MCTS trên mọi trạng thái 3x3, đếm số trạng thái chọn sai.
    Với mỗi trạng thái còn chọn thêm theo max-W/N TỪ CÙNG CÂY (cho E4) và đếm số lần hai quy tắc khác nhau."""
    states, opt = task["states"], task["optimal"]
    n_wrong = n_wrong_wn = n_differ = 0
    for i, s in enumerate(states):
        agent = task["make_agent"](seed=task["seed"] * 100_003 + i)   # seed riêng cho từng (seed, trạng thái)
        mv = agent.select_move(s)
        n_wrong += mv not in opt[i]
        if task["also_maxWN"]:
            table = agent.last_stats()["root"]
            rng = random.Random(task["seed"] * 100_003 + i)
            mv_n = _pick_from_table(table, "maxN", rng)
            mv_wn = _pick_from_table(table, "maxWN", rng)
            n_wrong_wn += mv_wn not in opt[i]
            n_differ += mv_n != mv_wn
    n = len(states)
    return {"exp_id": task["exp_id"], "variant": task["variant"], "iters": task["iters"], "seed": task["seed"],
            "n_states": n, "n_wrong": n_wrong, "error_rate": round(n_wrong / n, 6),
            "n_wrong_maxWN": n_wrong_wn if task["also_maxWN"] else "",
            "n_differ": n_differ if task["also_maxWN"] else ""}


def run_error_rate(exp_id, variants, iters_list, seeds, out_csv, workers=None, also_maxWN=False):
    """variants: {tên: hàm dựng agent (iterations=..., seed=...) -> MCTSAgent}. Ghi một dòng mỗi (variant, iters, seed).
    Bỏ qua các (variant, iters, seed) đã có trong out_csv -> chạy lại là chạy tiếp."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        with open(out_csv) as f:
            done = {(r["variant"], int(r["iters"]), int(r["seed"])) for r in csv.DictReader(f)}
    print("Liệt kê trạng thái 3x3 và tính nước tối ưu bằng solver...", flush=True)
    states = all_states_3x3()
    optimal = [optimal_moves_3x3(s) for s in states]
    print(f"  {len(states)} trạng thái (mong đợi 4 520)", flush=True)
    tasks = [{"exp_id": exp_id, "variant": v, "iters": it, "seed": sd, "states": states, "optimal": optimal,
              "make_agent": partial(fn, iterations=it), "also_maxWN": also_maxWN}
             for v, fn in variants.items() for it in iters_list for sd in seeds if (v, it, sd) not in done]
    if not tasks:
        print("  Mọi task đã có trong", out_csv)
        return
    workers = workers or default_workers()
    print(f"Chạy {len(tasks)} task (variant x iters x seed) với {workers} tiến trình...", flush=True)
    t0 = time.time()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out_csv.exists()
    with open(out_csv, "a", newline="") as f, Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=ERR_COLUMNS)
        if is_new:
            w.writeheader()
        for row in pool.imap_unordered(_run_error_task, tasks):
            w.writerow(row)
            f.flush()
            extra = (f" | max-W/N sai {row['n_wrong_maxWN']}, khác nhau {row['n_differ']}"
                     if also_maxWN else "")
            print(f"  [{row['variant']:>10s} it={row['iters']:>4d} seed={row['seed']}] "
                  f"chọn sai {row['n_wrong']:>4d}/{row['n_states']} ({row['error_rate']:.4f}){extra}", flush=True)
    print(f"Xong sau {(time.time() - t0) / 60:.1f} phút -> {out_csv}")


def print_error_table(csv_path):
    """Bảng tỷ lệ chọn sai trung bình theo (variant, iters) – gộp các seed."""
    from collections import defaultdict
    acc = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            acc[(r["variant"], int(r["iters"]))].append(r)
    variants = sorted({v for v, _ in acc})
    iters = sorted({i for _, i in acc})
    print(f"\n  Tỷ lệ chọn sai (trung bình các seed) – {csv_path}")
    print(f"  {'variant':>12s}" + "".join(f"{i:>9d}" for i in iters))
    for v in variants:
        line = f"  {v:>12s}"
        for i in iters:
            rows = acc.get((v, i), [])
            line += f"{sum(float(r['error_rate']) for r in rows) / len(rows):9.4f}" if rows else f"{'-':>9s}"
        print(line)
