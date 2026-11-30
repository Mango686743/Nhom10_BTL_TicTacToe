"""exp_common.py – Phần dùng chung cho các script thí nghiệm E3–E7 (viết một lần, dùng lại).

Mỗi thí nghiệm = một LƯỚI các "ô" (cell), mỗi ô = một cặp đấu với một cấu hình (vd c=1.0, 500 iteration).
  - run_cells(): chạy song song các ô, MỖI Ô GHI MỘT FILE CSV RIÊNG trong results/raw/<exp>/
    (không bao giờ có hai tiến trình cùng ghi một file);
  - ô nào đã có file đủ số ván thì BỎ QUA -> máy tắt giữa đêm, chạy lại lệnh cũ là chạy tiếp;
  - merge_parts(): gộp các file của từng ô thành results/raw/<exp>.csv (đầu vào cho analysis/).
"""
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import HeuristicRollout, RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import COLUMNS, play_match


def load_config(path):
    with open(path) as f:
        return json.load(f)


def make_mcts(c, iterations=None, time_limit=None, rollout="random", final="maxN", seed=0):
    """MCTS theo cấu hình. final_move khác (maxWN) sẽ thêm ở E4."""
    ro = RandomRollout() if rollout == "random" else HeuristicRollout(epsilon=0.1, radius=1)
    if final == "maxN":
        fm = MaxN()
    else:
        from tttai.agents.final_move import MaxWN          # có ở K28 (E4)
        fm = MaxWN()
    return MCTSAgent(UCT(c), ro, fm, iterations=iterations, time_limit=time_limit, seed=seed)


def make_opponent(cfg_opp, seed=0):
    """Đối thủ cố định của E3 (và các thí nghiệm khác), theo cfg_opp["type"]:
      "alphabeta": Alpha-Beta của A [LT 6.1]  -> !!! hàm khởi tạo của A khác thì chỉ sửa chỗ này !!!
      "mcts"     : MCTS tham chiếu cố định (phương án dự phòng khi Alpha-Beta gây hiệu ứng sàn/trần)."""
    if cfg_opp["type"] == "alphabeta":
        from tttai.agents.alphabeta import AlphaBetaAgent
        return AlphaBetaAgent(depth=cfg_opp["depth"], ordering=cfg_opp["ordering"])
    if cfg_opp["type"] == "mcts":
        return make_mcts(cfg_opp["c"], iterations=cfg_opp["iterations"], rollout="random", final="maxN")
    raise ValueError(f"Không biết loại đối thủ: {cfg_opp['type']}")


def describe_opponent(cfg_opp):
    """Chuỗi mô tả đối thủ: in ra màn hình, ghi vào cột config_b của CSV và tên thư mục chạy thử."""
    if cfg_opp["type"] == "alphabeta":
        return f"alphabeta;depth={cfg_opp['depth']};ordering={cfg_opp['ordering']}"
    return f"mcts;c={cfg_opp['c']};iters={cfg_opp['iterations']};rollout=random;final=maxN"


def count_rows(path):
    if not path.exists():
        return 0
    with open(path) as f:
        return max(0, sum(1 for _ in f) - 1)          # trừ dòng tiêu đề


def _run_one(cell):
    """Chạy một ô trong tiến trình con. cell["make_a"], cell["make_b"]: functools.partial
    (không dùng lambda vì multiprocessing không gửi được lambda sang tiến trình con)."""
    part = Path(cell["part"])
    if count_rows(part) >= cell["games"]:
        return cell["label"], None, "đã có, bỏ qua"
    if part.exists():
        part.unlink()                                  # ô chạy dở lần trước -> chạy lại từ đầu cho sạch
    t0 = time.time()
    a = cell["make_a"]()
    b = cell["make_b"]()
    m, n, k = cell["board"]
    play_match(a, b, games=cell["games"], m=m, n=n, k=k, seed0=cell["seed0"], out_csv=part,
               exp_id=cell["exp_id"], config_a=cell["config_a"], config_b=cell["config_b"],
               random_open=cell["random_open"])
    return cell["label"], summarize(part), f"{time.time() - t0:.0f}s"


def summarize(path):
    """W/D/L và tỷ lệ điểm (W + 0.5D)/n của bên A trong một file CSV."""
    with open(path) as f:
        res = [r["result_a"] for r in csv.DictReader(f)]
    w, d, l = res.count("win"), res.count("draw"), res.count("loss")
    n = len(res)
    return {"W": w, "D": d, "L": l, "n": n, "score": (w + 0.5 * d) / n if n else float("nan")}


def run_cells(cells, workers):
    """Chạy các ô song song, in một dòng mỗi khi xong một ô."""
    workers = workers or max(1, (os.cpu_count() or 2) - 2)      # chừa 2 nhân cho máy còn dùng được
    print(f"Chạy {len(cells)} ô với {workers} tiến trình song song...", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for label, s, info in pool.imap_unordered(_run_one, cells):
            if s is None:
                print(f"  [{label}] {info}", flush=True)
            else:
                print(f"  [{label}] W/D/L = {s['W']}/{s['D']}/{s['L']}  điểm = {s['score']:.2f}  ({info})",
                      flush=True)
    print(f"Xong sau {(time.time() - t0) / 60:.1f} phút.")


def merge_parts(part_dir, out_csv):
    parts = sorted(Path(part_dir).glob("*.csv"))
    out = Path(out_csv)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        total = 0
        for p in parts:
            with open(p) as g:
                for row in csv.DictReader(g):
                    w.writerow(row)
                    total += 1
    print(f"Đã gộp {len(parts)} file -> {out} ({total} ván)")