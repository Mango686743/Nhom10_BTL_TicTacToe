"""e5_rollout.py – E5 (K30): rollout heuristic vs rollout ngẫu nhiên (RQ5, Bảng VI) [LT 6.7].

A = MCTS rollout heuristic (thắng ngay -> chặn ngay -> lân cận bán kính 1, ε=0.1), B = MCTS rollout ngẫu nhiên,
cùng c, đấu trực tiếp trên 9x9, đổi lượt, khai cuộc cân bằng, 100 ván mỗi mức:
  --same-iters : cùng số iteration {200, 1000, 3000}             -> heuristic "thông minh hơn" mỗi rollout
  --same-time  : cùng thời gian 0.5 và 1.0 giây mỗi nước          -> nhưng chậm hơn: ít rollout hơn trong cùng thời gian
                 (số tiến trình mặc định = một nửa số luồng CPU: chạy quá nhiều thì mỗi tiến trình bị chia CPU,
                  được ít iteration hơn -> số liệu sai. KHÔNG dùng máy làm việc nặng khác trong lúc chạy phần này)
  --part3x3    : tỷ lệ chọn sai trên 4 520 trạng thái 3x3 với hai loại rollout, 10–200 iteration, 5 seed
Không có cờ nào = chạy cả ba phần lần lượt.  Chạy khói trước: thêm --smoke (vài giây, ghi vào *_smoke).
Kết quả: results/raw/e5/ + results/raw/e5.csv (cột config_a/config_b ghi rõ iters= hoặc time=),
         results/raw/e5_3x3.csv. "Rollout/giây" của Bảng VI = nodes/time trong CSV (mỗi iteration một rollout),
         được in ở bảng tổng kết (cột it/s A, it/s B).
"""
import argparse
from functools import partial

from exp_common import (ROOT, default_workers, describe_mcts, load_config, make_mcts, match_cells,
                        merge_parts, print_error_table, print_summary_by_config, run_cells, run_error_rate)


def match_part(cfg, kind, workers):
    c = cfg["c"]
    part_dir = ROOT / f"results/raw/{cfg['exp_id']}"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells, parts = [], {}
    if kind == "iters":
        sub = cfg["same_iters"]
        budgets = [("iterations", b, f"heur-vs-rand it={b}") for b in sub["budgets"]]
    else:
        sub = cfg["same_time"]
        budgets = [("time_limit", t, f"heur-vs-rand t={t}s") for t in sub["seconds"]]
    for key, val, label in budgets:
        kw = {key: val}
        cl = match_cells(label, part_dir, sub["games"], sub["chunk"], cfg["seed0"], cfg["board"],
                         cfg["random_open"], cfg["exp_id"],
                         partial(make_mcts, c, rollout="heuristic", **kw),
                         partial(make_mcts, c, rollout="random", **kw),
                         describe_mcts(c, rollout="heuristic", **kw),
                         describe_mcts(c, rollout="random", **kw))
        cells += cl
        parts[label] = [x["part"] for x in cl]
    print("=" * 72)
    print(f"E5 – {'CÙNG ITERATION' if kind == 'iters' else 'CÙNG THỜI GIAN'} (A = heuristic, B = ngẫu nhiên)")
    run_cells(cells, workers)
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--same-iters", action="store_true")
    ap.add_argument("--same-time", action="store_true")
    ap.add_argument("--part3x3", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="áp dụng cho phần cùng iteration và 3x3")
    args = ap.parse_args()
    cfg = load_config(ROOT / "experiments/configs/e5.json")
    if args.smoke:
        cfg["exp_id"] += "_smoke"
        cfg["same_iters"].update(budgets=[50], games=2, chunk=2)
        cfg["same_time"].update(seconds=[0.05], games=2, chunk=2)
        cfg["board3"].update(iterations=[10], seeds=[0])
    run_all = not (args.same_iters or args.same_time or args.part3x3)
    parts = {}

    if args.same_iters or run_all:
        parts.update(match_part(cfg, "iters", args.workers or cfg["workers"] or default_workers()))
    if args.same_time or run_all:
        parts.update(match_part(cfg, "time", default_workers(time_based=True)))
    if parts:
        merge_parts(ROOT / f"results/raw/{cfg['exp_id']}", ROOT / f"results/raw/{cfg['exp_id']}.csv")
        print("\nTỔNG KẾT (A = heuristic, B = ngẫu nhiên; điểm A > 0.5 nghĩa là heuristic tốt hơn;"
              " it/s = iteration = rollout mỗi giây):")
        print_summary_by_config(parts)

    if args.part3x3 or run_all:
        b3 = cfg["board3"]
        variants = {"random": partial(make_mcts, b3["c"], rollout="random", final="maxN"),
                    "heuristic": partial(make_mcts, b3["c"], rollout="heuristic", final="maxN")}
        out = ROOT / f"results/raw/{cfg['exp_id']}_3x3.csv"
        print("=" * 72)
        print("E5 – 3x3: tỷ lệ chọn sai theo loại rollout")
        run_error_rate(cfg["exp_id"], variants, b3["iterations"], b3["seeds"], out,
                       args.workers or cfg["workers"] or default_workers())
        print_error_table(out)


if __name__ == "__main__":
    main()
