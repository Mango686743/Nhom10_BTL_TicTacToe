"""e3_c_iters.py – E3 (K25): ảnh hưởng của c và số iteration lên tỷ lệ điểm (RQ3) [LT 6.5].

Lưới: c ∈ {0.5, 1.0, 1.4, 2.0} × iteration ∈ {100, 200, 500, 1000, 2000, 5000} = 24 ô,
mỗi ô: MCTS (A) đấu Alpha-Beta cố định (B) 50 ván trên 9x9 (k=5), đổi lượt, khai cuộc cân bằng.
Tham số nằm trong experiments/configs/e3.json (đổi ở đó, không sửa code).

Chạy khói trước khi commit (vài giây, kiểm tra code chạy được, không phải số liệu thật):
     python experiments/e3_c_iters.py --config experiments/configs/e3_smoke.json
     rồi xoá results/raw/e3smoke và results/raw/e3smoke.csv.

Hai bước [K25]:
  1) python experiments/e3_c_iters.py --pilot
     10 ván ở HAI ĐẦU ngân sách (100 và 5000 iteration, c=1.4) để kiểm tra đối thủ có hợp lý không:
       - MCTS 100 it đã thắng gần hết (điểm >= 0.9)  -> HIỆU ỨNG TRẦN: đối thủ quá yếu -> tăng depth lên 3
       - MCTS 5000 it vẫn thua gần hết (điểm <= 0.1) -> HIỆU ỨNG SÀN: đối thủ quá mạnh -> giảm depth xuống 1
     [LT 6.1]. Sửa "depth" trong e3.json rồi chạy lại --pilot đến khi hợp lý; ghi cấu hình đã chốt vào logbook.
  2) python experiments/e3_c_iters.py
     Chạy đủ 24 ô song song -> results/raw/e3/*.csv (mỗi ô một file) -> gộp thành results/raw/e3.csv.
     Máy tắt giữa chừng: chạy lại đúng lệnh này, các ô đã xong sẽ được bỏ qua.

Phần 3x3 (tỷ lệ chọn sai theo c, đấu bộ giải hoàn hảo thì không thể thắng nên dùng độ đo này [LT 6.5]):
     python experiments/e3_c_iters.py --part3x3      -> results/raw/e3_3x3.csv

Mọi ô dùng CÙNG seed0 -> cùng 25 khai cuộc, cùng seed ván: khác biệt giữa các ô chỉ đến từ (c, iteration),
không phải do may rủi khai cuộc (kỹ thuật "common random numbers").
"""
import argparse
import sys
from functools import partial
from pathlib import Path

from exp_common import (describe_opponent, load_config, make_mcts, make_opponent, merge_parts,
                        print_error_table, run_cells, run_error_rate, summarize)

ROOT = Path(__file__).resolve().parents[1]
CFG = None          # nạp trong main() theo --config


def _load(path):
    global CFG
    CFG = load_config(path)


def make_cells(c_values, iter_list, games, part_dir):
    m, n, k = CFG["board"]
    opp = CFG["opponent"]
    cells = []
    for c in c_values:
        for it in iter_list:
            label = f"c={c:<4} it={it:<5}"
            cells.append({
                "label": label,
                "part": str(part_dir / f"c{c}_it{it:05d}.csv"),
                "games": games,
                "seed0": CFG["seed0"],
                "board": CFG["board"],
                "random_open": CFG["random_open"],
                "exp_id": CFG["exp_id"],
                "make_a": partial(make_mcts, c, iterations=it, rollout="random", final="maxN"),
                "make_b": partial(make_opponent, opp),
                "config_a": f"c={c};iters={it};rollout=random;final=maxN",
                "config_b": describe_opponent(opp),
            })
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="chạy thử 10 ván ở 2 đầu ngân sách")
    ap.add_argument("--part3x3", action="store_true",
                    help="phần 3x3: tỷ lệ chọn sai trên 4 520 trạng thái theo từng c [LT 6.5]")
    ap.add_argument("--workers", type=int, default=None, help="số tiến trình song song")
    ap.add_argument("--config", default=str(ROOT / "experiments/configs/e3.json"),
                    help="file cấu hình (mặc định e3.json; chạy khói: e3_smoke.json)")
    args = ap.parse_args()
    _load(args.config)
    workers = args.workers or CFG["workers"]
    opp = CFG["opponent"]

    print("=" * 70)
    print(f"E3 | bàn {CFG['board']} | đối thủ: {describe_opponent(opp)}")
    print("=" * 70)

    if args.part3x3:
        b3 = CFG["board3"]
        variants = {f"c={c}": partial(make_mcts, c, rollout="random", final="maxN") for c in CFG["c_values"]}
        out = ROOT / f"results/raw/{CFG['exp_id']}_3x3.csv"
        run_error_rate(CFG["exp_id"], variants, b3["iterations"], b3["seeds"], out, workers)
        print_error_table(out)
        return

    if args.pilot:
        p = CFG["pilot"]
        tag = describe_opponent(opp).replace(";", "_").replace("=", "")
        part_dir = ROOT / f"results/raw/{CFG['exp_id']}_pilot/{tag}"
        part_dir.mkdir(parents=True, exist_ok=True)
        cells = make_cells([p["c"]], p["iterations"], p["games"], part_dir)
        run_cells(cells, workers)
        lo = summarize([cells[0]["part"]])["score"]
        hi = summarize([cells[-1]["part"]])["score"]
        print("\n----- KẾT LUẬN CHẠY THỬ -----")
        print(f"  MCTS {p['iterations'][0]} it: điểm {lo:.2f} | MCTS {p['iterations'][-1]} it: điểm {hi:.2f}")
        if lo >= p["ceiling"]:
            print(f"  -> HIỆU ỨNG TRẦN (>= {p['ceiling']}): đối thủ quá yếu. Alpha-Beta: tăng 'depth'; "
                  f"MCTS tham chiếu: tăng 'iterations'. Sửa e3.json rồi chạy lại --pilot.")
        elif hi <= p["floor"]:
            print(f"  -> HIỆU ỨNG SÀN (<= {p['floor']}): đối thủ quá mạnh. Alpha-Beta: giảm 'depth' "
                  f"(đã là 1 mà vẫn sàn -> đổi sang đối thủ MCTS tham chiếu, xem e3.json); "
                  f"MCTS tham chiếu: giảm 'iterations'.")
        else:
            print("  -> Hợp lý: hai đầu ngân sách cho điểm khác nhau. Ghi cấu hình đối thủ vào logbook rồi chạy đầy đủ:")
            print("     python experiments/e3_c_iters.py")
        return

    part_dir = ROOT / f"results/raw/{CFG['exp_id']}"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells = make_cells(CFG["c_values"], CFG["iterations"], CFG["games"], part_dir)
    # Ô tốn nhất chạy trước -> các tiến trình kết thúc gần cùng lúc (không để 1 ô 5000 it chạy một mình ở cuối)
    cells.sort(key=lambda cl: -int(cl["config_a"].split("iters=")[1].split(";")[0]))
    run_cells(cells, workers)
    merge_parts(part_dir, ROOT / f"results/raw/{CFG['exp_id']}.csv")


if __name__ == "__main__":
    main()
