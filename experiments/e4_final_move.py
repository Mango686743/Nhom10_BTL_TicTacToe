"""e4_final_move.py – E4 (K28): chọn nước cuối theo max-N hay max-W/N (RQ4, Bảng V) [LT 6.6].

  - 9x9 (mặc định): MCTS(max-N) [A] đấu trực tiếp MCTS(max-W/N) [B], cùng c, cùng ngân sách,
    ngân sách {100, 300, 1000}, 100 ván mỗi mức, đổi lượt, khai cuộc cân bằng.
        python experiments/e4_final_move.py                -> results/raw/e4/ + results/raw/e4.csv
  - 3x3 (--part3x3): tỷ lệ chọn sai của HAI quy tắc trên 4 520 trạng thái, 10–200 iteration, 5 seed.
    Hai quy tắc chọn trên CÙNG một cây -> đếm luôn tỷ lệ nước mà hai quy tắc chọn KHÁC nhau [LT 6.6, "Bổ sung"].
        python experiments/e4_final_move.py --part3x3      -> results/raw/e4_3x3.csv
  - Chạy khói trước khi chạy thật (vài giây, ghi vào thư mục *_smoke, xoá sau):
        python experiments/e4_final_move.py --smoke ; python experiments/e4_final_move.py --smoke --part3x3
Tham số: experiments/configs/e4.json. Máy tắt giữa chừng -> chạy lại đúng lệnh, phần đã xong được bỏ qua.
Mong đợi [LT 6.6]: khác biệt rõ ở ngân sách nhỏ, mờ dần ở ngân sách lớn.
"""
import argparse
from functools import partial

from exp_common import (ROOT, default_workers, describe_mcts, load_config, make_mcts, match_cells,
                        merge_parts, print_error_table, print_summary_by_config, run_cells, run_error_rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part3x3", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="chạy khói: 2 ván / 1 seed, ghi vào *_smoke")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(ROOT / "experiments/configs/e4.json")
    if args.smoke:
        cfg.update(exp_id=cfg["exp_id"] + "_smoke", budgets=[50], games=2, chunk=2)
        cfg["board3"].update(iterations=[10], seeds=[0])
    workers = args.workers or cfg["workers"] or default_workers()
    c = cfg["c"]

    if args.part3x3:
        b3 = cfg["board3"]
        variants = {"c=" + str(b3["c"]): partial(make_mcts, b3["c"], rollout="random", final="maxN")}
        out = ROOT / f"results/raw/{cfg['exp_id']}_3x3.csv"
        run_error_rate(cfg["exp_id"], variants, b3["iterations"], b3["seeds"], out, workers, also_maxWN=True)
        print_error_table(out)
        print("  (cột n_wrong = max-N, n_wrong_maxWN = max-W/N, n_differ = số trạng thái hai quy tắc chọn khác nhau)")
        return

    part_dir = ROOT / f"results/raw/{cfg['exp_id']}"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells, parts = [], {}
    for b in cfg["budgets"]:
        label = f"maxN-vs-maxWN it={b}"
        cl = match_cells(label, part_dir, cfg["games"], cfg["chunk"], cfg["seed0"], cfg["board"],
                         cfg["random_open"], cfg["exp_id"],
                         partial(make_mcts, c, iterations=b, final="maxN"),
                         partial(make_mcts, c, iterations=b, final="maxWN"),
                         describe_mcts(c, iterations=b, final="maxN"),
                         describe_mcts(c, iterations=b, final="maxWN"))
        cells += cl
        parts[label] = [x["part"] for x in cl]
    cells.sort(key=lambda x: -int(x["config_a"].split("iters=")[1].split(";")[0]))   # ô tốn nhất chạy trước
    run_cells(cells, workers)
    merge_parts(part_dir, ROOT / f"results/raw/{cfg['exp_id']}.csv")
    print("\nTỔNG KẾT (A = max-N, B = max-W/N; điểm A > 0.5 nghĩa là max-N tốt hơn):")
    print_summary_by_config(parts)


if __name__ == "__main__":
    main()
