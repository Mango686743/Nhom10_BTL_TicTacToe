"""e7_improvement.py – E7 (K38 tinh chỉnh + K39 đánh giá): ablation UCT / UCT+V / UCT+P / UCT-VP (RQ7, Bảng VIII) [LT 7.3.5].

CHẠY THEO THỨ TỰ (mỗi bước tự ghi file cho bước sau, không cần sửa tay cấu hình):
  1) --tau       Hiệu chỉnh τ TỪ DỮ LIỆU: tự chơi vài ván MCTS trên 9x9, đo Δ = move_delta của mọi nước hợp lệ ở mọi
                 thế cờ gặp được, chọn τ sao cho phân vị 90% của |Δ| ứng với H = 0.9 (τ = q90 / ln 9) [LT 7.3.5 ý 1:
                 "H trải đều trong (0.1; 0.9) trên các thế cờ thực tế"]. In biểu đồ tần suất H dạng chữ để kiểm tra.
                 -> results/raw/e7_tau.json, results/raw/e7_deltas.csv                                  (khoảng 1 phút)
  2) --tune      K38: mỗi cấu hình đấu MCTS tham chiếu cố định (c=1.4, 1000 it) 40 ván ở 1000 it, quét c (và λ cho 2
                 cấu hình có tiên nghiệm), trên BỘ SEED RIÊNG (72000+) không dùng lại khi đánh giá.
                 -> experiments/configs/e7_tuned.json (bộ tham số tốt nhất mỗi cấu hình)                 (khoảng 10 phút)
  3) --part3x3   H1: tỷ lệ chọn sai trên 4 520 trạng thái 3x3 của UCT và UCT+V (λ=0) theo c và iteration
                 -> results/raw/e7_3x3.csv                                                              (khoảng 2 phút)
  4) --eval      K39: UCT+V, UCT+P, UCT-VP (đã tinh chỉnh) đấu trực tiếp UCT (đã tinh chỉnh) ở {300, 1000, 3000} it,
                 100 ván mỗi mức, seed mới (73000+). H2, H3.  -> results/raw/e7/, results/raw/e7.csv     (khoảng 10–20 phút)
  5) --same-time Như (4) nhưng 1.0 giây mỗi nước (UCT-VP tốn thêm chi phí tính Δ). Ít tiến trình hơn, KHÔNG dùng máy
                 làm việc nặng khác trong lúc chạy.          -> results/raw/e7/, gộp vào e7.csv           (khoảng 20–30 phút)
Chạy khói trước khi chạy thật: thêm --smoke vào từng lệnh (vài giây, ghi vào *_smoke, xoá sau).
Bộ thế cờ chiến thuật [LT 7.3.5 ý 4] dùng file positions/tactics_9x9.json của A (K36) – làm ở bước sau khi A có file.
Một cải tiến được coi là có ý nghĩa nếu khoảng tin cậy 95% của tỷ lệ điểm nằm hoàn toàn trên 0.5 [LT 7.3.5 ý 3].
"""
import argparse
import csv
import json
import math
import random
from functools import partial

from exp_common import (ROOT, default_workers, describe_opponent, describe_vp, load_config, make_mcts,
                        make_opponent, make_vp, match_cells, merge_parts, print_error_table,
                        print_summary_by_config, run_cells, run_error_rate, summarize)

from tttai.agents.uctvp import ABLATION

CFG_PATH = ROOT / "experiments/configs/e7.json"
TUNED_PATH = ROOT / "experiments/configs/e7_tuned.json"


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


# ======================================================================
#  1) Hiệu chỉnh τ từ dữ liệu
# ======================================================================
def calibrate_tau(cfg):
    from tttai.agents.evaluation import move_delta
    from tttai.arena import play_game, random_opening
    tc = cfg["tau_calibration"]
    m, n, k = cfg["board"]
    positions = []

    def collect(state, move, agent):                     # on_move: lưu bản sao thế cờ sau mỗi nước
        if not state.is_terminal():
            positions.append(state.copy())

    for g in range(tc["games"]):
        a = make_mcts(tc["c"], iterations=tc["iters"], seed=tc["seed0"] + 2 * g)
        b = make_mcts(tc["c"], iterations=tc["iters"], seed=tc["seed0"] + 2 * g + 1)
        op = random_opening(m, n, random.Random(f"opening-{tc['seed0'] + g}"))
        play_game(a, b, m, n, k, opening=op, on_move=collect)
    deltas = []
    for s in positions:
        for mv in s.legal_moves():
            deltas.append(move_delta(s, mv, s.to_move))
    mags = sorted(abs(d) for d in deltas)
    q = lambda p: mags[min(len(mags) - 1, int(p * len(mags)))]
    tau = max(q(tc["quantile"]), 1e-9) / math.log(9)        # H(q90) = 1/(1+e^-ln9) = 0.9
    print(f"  {len(positions)} thế cờ, {len(deltas)} nước hợp lệ được đo Δ")
    print(f"  Δ: min {min(deltas):.1f} | trung vị {sorted(deltas)[len(deltas) // 2]:.1f} | max {max(deltas):.1f}")
    print(f"  |Δ| phân vị 50/75/90/99%: {q(0.5):.1f} / {q(0.75):.1f} / {q(0.9):.1f} / {q(0.99):.1f}")
    print(f"  -> τ = q90(|Δ|) / ln 9 = {q(0.9):.2f} / {math.log(9):.3f} = {tau:.3f}")
    hs = [1 / (1 + math.exp(-max(-60, min(60, d / tau)))) for d in deltas]
    print("  Tần suất H với τ này (mỗi # ≈ 1% số nước):")
    for lo in [i / 10 for i in range(10)]:
        frac = sum(lo <= h < lo + 0.1 or (lo == 0.9 and h == 1.0) for h in hs) / len(hs)
        print(f"    [{lo:.1f}, {lo + 0.1:.1f})  {frac:6.1%}  " + "#" * round(frac * 100))
    inside = sum(0.1 < h < 0.9 for h in hs) / len(hs)
    print(f"  Tỷ lệ H nằm trong (0.1; 0.9): {inside:.1%}")
    out = ROOT / f"results/raw/{cfg['exp_id']}_tau.json"
    json.dump({"tau": tau, "quantile": tc["quantile"], "q_abs_delta": q(tc["quantile"]), "n_moves": len(deltas),
               "n_positions": len(positions), "frac_H_in_0.1_0.9": inside}, open(out, "w"), indent=2)
    with open(ROOT / f"results/raw/{cfg['exp_id']}_deltas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delta"])
        w.writerows([[d] for d in deltas])
    print(f"  -> {out}")


def load_tau(cfg):
    path = ROOT / f"results/raw/{cfg['exp_id']}_tau.json"
    if not path.exists():
        raise SystemExit(f"Chưa có {path}. Chạy bước 1 trước:  python experiments/e7_improvement.py --tau")
    return json.load(open(path))["tau"]


# ======================================================================
#  2) Tinh chỉnh (K38)
# ======================================================================
def tune(cfg, workers):
    tau = load_tau(cfg)
    tn = cfg["tune"]
    ref = tn["reference"]
    part_dir = ROOT / f"results/raw/{cfg['exp_id']}_tune"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells, parts, grid = [], {}, {}
    for name, (uv, has_prior) in ABLATION.items():
        for c in tn["c_values"]:
            for lam in (tn["lam_values"] if has_prior else [0.0]):
                label = f"{name} c={c} lam={lam}"
                cl = match_cells(label, part_dir, tn["games"], tn["chunk"], tn["seed0"], cfg["board"], True,
                                 cfg["exp_id"] + "_tune",
                                 partial(make_vp, c, uv, lam, tau, iterations=tn["iters"]),
                                 partial(make_opponent, ref),
                                 describe_vp(name, c, uv, lam, tau, iterations=tn["iters"]),
                                 describe_opponent(ref))
                cells += cl
                parts[label] = [x["part"] for x in cl]
                grid[label] = (name, c, lam)
    run_cells(cells, workers)
    print("\nTỔNG KẾT TINH CHỈNH (điểm = tỷ lệ điểm trước MCTS tham chiếu c=1.4, 1000 it):")
    print_summary_by_config(parts)
    best = {}
    for label, (name, c, lam) in grid.items():
        s = summarize(parts[label])
        if name not in best or s["score"] > best[name]["score"]:      # hòa điểm -> giữ cấu hình gặp trước
            best[name] = {"c": c, "lam": lam, "score": s["score"], "n": s["n"]}
    tuned = {"tau": tau, "configs": {}}
    print("\nBỘ THAM SỐ TỐT NHẤT (ghi vào e7_tuned.json):")
    for name, b in best.items():
        uv, _ = ABLATION[name]
        lo, hi = wilson(b["score"], b["n"])
        tuned["configs"][name] = {"c": b["c"], "use_variance": uv, "lam": b["lam"]}
        print(f"  {name:7s} c={b['c']:<5} λ={b['lam']:<4} điểm {b['score']:.2f} [{lo:.2f}, {hi:.2f}]")
    json.dump(tuned, open(TUNED_PATH, "w"), indent=2)
    print(f"  -> {TUNED_PATH}")


def load_tuned():
    if not TUNED_PATH.exists():
        raise SystemExit(f"Chưa có {TUNED_PATH}. Chạy bước 2 trước:  python experiments/e7_improvement.py --tune")
    return json.load(open(TUNED_PATH))


# ======================================================================
#  3) 3x3 – H1
# ======================================================================
def part3x3(cfg, workers):
    b3 = cfg["board3"]
    variants = {}
    for c in b3["c_values"]:
        variants[f"UCT c={c}"] = partial(make_vp, c, False, 0.0, 1.0)
        variants[f"UCT+V c={c}"] = partial(make_vp, c, True, 0.0, 1.0)
    out = ROOT / f"results/raw/{cfg['exp_id']}_3x3.csv"
    run_error_rate(cfg["exp_id"], variants, b3["iterations"], b3["seeds"], out, workers)
    print_error_table(out)


# ======================================================================
#  4) + 5) Đánh giá (K39)
# ======================================================================
def evaluate(cfg, workers, kind):
    tuned = load_tuned()
    tau, cf = tuned["tau"], tuned["configs"]
    base = cf["UCT"]
    sub = cfg["eval"] if kind == "iters" else cfg["same_time"]
    budgets = ([("iterations", b, f"it={b}") for b in sub["budgets"]] if kind == "iters"
               else [("time_limit", t, f"t={t}s") for t in sub["seconds"]])
    part_dir = ROOT / f"results/raw/{cfg['exp_id']}"
    part_dir.mkdir(parents=True, exist_ok=True)
    cells, parts = [], {}
    for name in ("UCT+V", "UCT+P", "UCT-VP"):
        p = cf[name]
        for key, val, tag in budgets:
            kw = {key: val}
            label = f"{name}-vs-UCT {tag}"
            cl = match_cells(label, part_dir, sub["games"], sub["chunk"], sub["seed0"], cfg["board"], True,
                             cfg["exp_id"],
                             partial(make_vp, p["c"], p["use_variance"], p["lam"], tau, **kw),
                             partial(make_vp, base["c"], False, 0.0, tau, **kw),
                             describe_vp(name, p["c"], p["use_variance"], p["lam"], tau, **kw),
                             describe_vp("UCT", base["c"], False, 0.0, tau, **kw))
            cells += cl
            parts[label] = [x["part"] for x in cl]
    print("=" * 72)
    print(f"E7 – ĐÁNH GIÁ {'CÙNG ITERATION' if kind == 'iters' else 'CÙNG THỜI GIAN'} (A = cấu hình, B = UCT đã tinh chỉnh)")
    run_cells(cells, workers)
    merge_parts(part_dir, ROOT / f"results/raw/{cfg['exp_id']}.csv")
    print("\nTỔNG KẾT (điểm A > 0.5: cấu hình tốt hơn UCT; CÓ Ý NGHĨA nếu cả khoảng tin cậy 95% > 0.5):")
    for label, ps in parts.items():
        s = summarize(ps)
        lo, hi = wilson(s["score"], s["n"])
        verdict = "CÓ Ý NGHĨA (tốt hơn)" if lo > 0.5 else ("kém hơn rõ" if hi < 0.5 else "chưa phân biệt được")
        print(f"  {label:28s} {s['W']:>3d}/{s['D']:>3d}/{s['L']:>3d}  điểm {s['score']:.2f} [{lo:.2f}, {hi:.2f}]"
              f"  it/s A {s['ips_a']:7,.0f}  B {s['ips_b']:7,.0f}  -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    for flag in ("--tau", "--tune", "--part3x3", "--eval", "--same-time"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(CFG_PATH)
    global TUNED_PATH
    if args.smoke:
        cfg["exp_id"] += "_smoke"
        TUNED_PATH = ROOT / "results/raw/e7_smoke_tuned.json"
        cfg["tau_calibration"].update(games=1, iters=50)
        cfg["tune"].update(c_values=[1.4], lam_values=[1.0], iters=50, games=2, chunk=2)
        cfg["tune"]["reference"]["iterations"] = 50
        cfg["eval"].update(budgets=[50], games=2, chunk=2)
        cfg["same_time"].update(seconds=[0.05], games=2, chunk=2)
        cfg["board3"].update(c_values=[1.4], iterations=[10], seeds=[0])
    workers = args.workers or cfg["workers"] or default_workers()
    if not any((args.tau, args.tune, args.part3x3, args.eval, args.same_time)):
        ap.error("chọn một bước: --tau, --tune, --part3x3, --eval hoặc --same-time (xem docstring đầu file)")
    if args.tau:
        print("=" * 72 + "\nE7 bước 1 – hiệu chỉnh τ từ dữ liệu")
        calibrate_tau(cfg)
    if args.tune:
        print("=" * 72 + "\nE7 bước 2 – tinh chỉnh (K38)")
        tune(cfg, workers)
    if args.part3x3:
        print("=" * 72 + "\nE7 bước 3 – 3x3, H1: UCT vs UCT+V")
        part3x3(cfg, workers)
    if args.eval:
        evaluate(cfg, workers, "iters")
    if args.same_time:
        evaluate(cfg, default_workers(time_based=True), "time")


if __name__ == "__main__":
    main()
