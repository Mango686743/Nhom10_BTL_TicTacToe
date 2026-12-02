"""make_tables_b.py – K42: sinh các bảng phần B (Bảng III, IV, V, VI, VIII) từ CSV -> results/tables/*.tex

Chạy ở gốc repo:  python analysis/make_tables_b.py
Mỗi bảng: (1) in ra màn hình dạng chữ để đọc/đối chiếu ngay; (2) ghi file .tex chỉ chứa phần tabular
-> trong report/main.tex bọc bằng môi trường table + \\caption như mẫu của A:
        \\begin{table}[t]\\centering \\caption{...}\\label{tab:...}
        \\input{tables/t3_c_iters.tex}
        \\end{table}
Vì sao sinh tự động: mọi con số trong bài phải KHỚP bảng sinh từ dữ liệu thô [LT 8.3, Phụ lục B];
chạy lại thí nghiệm -> chạy lại script này là bảng tự cập nhật, không chép tay số nào.

Tỷ lệ điểm = (thắng + 0.5·hòa) / số ván, kèm khoảng tin cậy Wilson 95% [KTN 5.5].
File phần A (Bảng I, II) do analysis/make_tables.py của A sinh, không nằm ở đây (tránh xung đột khi merge).
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
OUT = ROOT / "results/tables"


# ======================================================================
#  Tiện ích chung
# ======================================================================
def wilson(p, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def parse_config(s):
    """'c=0.5;iters=100;rollout=random' -> {'c': '0.5', 'iters': '100', ...}; phần không có '=' (tên cấu hình) -> 'name'."""
    out = {}
    for kv in s.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
        elif kv:
            out["name"] = kv
    return out


def read_games(path, key_fn):
    """Gộp ván theo khóa key_fn(row) -> {khóa: {'W','D','L','n','na','ta','nb','tb'}}."""
    acc = defaultdict(lambda: {"W": 0, "D": 0, "L": 0, "n": 0, "na": 0, "ta": 0.0, "nb": 0, "tb": 0.0})
    with open(path) as f:
        for r in csv.DictReader(f):
            a = acc[key_fn(r)]
            a[{"win": "W", "draw": "D", "loss": "L"}[r["result_a"]]] += 1
            a["n"] += 1
            a["na"] += int(r["nodes_a"] or 0); a["ta"] += float(r["time_a"] or 0)
            a["nb"] += int(r["nodes_b"] or 0); a["tb"] += float(r["time_b"] or 0)
    return acc


def score(a):
    p = (a["W"] + 0.5 * a["D"]) / a["n"]
    lo, hi = wilson(p, a["n"])
    return p, lo, hi


def fmt_score(a, compact=False, bold_if_sig=False):
    """'0.66 [0.56, 0.75]' (hoặc gọn '.66 [.56,.75]'); in đậm nếu cả khoảng tin cậy > 0.5 (cải tiến có ý nghĩa)."""
    p, lo, hi = score(a)
    if compact:
        f = lambda x: f"{x:.2f}".lstrip("0") if x < 1 else "1.00"
        txt = f"{f(p)} [{f(lo)},{f(hi)}]"
    else:
        txt = f"{p:.2f} [{lo:.2f}, {hi:.2f}]"
    return f"\\textbf{{{txt}}}" if bold_if_sig and lo > 0.5 else txt


def wdl(a):
    return f"{a['W']}/{a['D']}/{a['L']}"


def read_error(path):
    """CSV tỷ lệ chọn sai -> {variant: {iters: [hàng của từng seed]}}."""
    acc = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            acc[r["variant"]][int(r["iters"])].append(r)
    return acc


def mean(rows, col, denom="n_states"):
    return sum(int(r[col]) / int(r[denom]) for r in rows) / len(rows)


def write_tex(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.tex"
    path.write_text("% Sinh tự động bởi analysis/make_tables_b.py – KHÔNG sửa tay\n" + "\n".join(lines) + "\n")
    print(f"  -> {path}")


def skip(path):
    print(f"  BỎ QUA: chưa có {path}")


# ======================================================================
#  Bảng III – E3: W/D/L theo c ở 1000 và 5000 iteration (9x9)
# ======================================================================
def table3():
    print("\n=== Bảng III (E3): W/D/L theo c, 9x9 ===")
    path = RAW / "e3.csv"
    if not path.exists():
        return skip(path)
    acc = read_games(path, lambda r: (float(parse_config(r["config_a"])["c"]),
                                      int(parse_config(r["config_a"])["iters"])))
    cs = sorted({c for c, _ in acc})
    budgets = [b for b in (1000, 5000) if any(i == b for _, i in acc)]
    print(f"  {'c':>5s} " + "".join(f"| {b} it: W/D/L   điểm [CI 95%]       " for b in budgets))
    lines = [r"\footnotesize", r"\begin{tabular}{l" + "rc" * len(budgets) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{b} iterations}}" for b in budgets) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(budgets))),
             "$c$ & " + " & ".join("W/D/L & Score [95\\% CI]" for _ in budgets) + r" \\", r"\midrule"]
    for c in cs:
        cells = [(wdl(acc[(c, b)]), fmt_score(acc[(c, b)])) for b in budgets]
        print(f"  {c:>5} " + "".join(f"| {w:>9s}  {s:<22s}" for w, s in cells))
        lines.append(f"{c} & " + " & ".join(f"{w} & {s}" for w, s in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("t3_c_iters", lines)


# ======================================================================
#  Bảng IV – E0: W, N, W/N tại gốc
# ======================================================================
def table4():
    print("\n=== Bảng IV (E0): nước đúng ở gốc – N, W, W/N (seed 0) và số seed chọn đúng ===")
    path = RAW / "e0.csv"
    if not path.exists():
        return skip(path)
    correct = {"de_3x3": 8, "block_9x9": 40}
    label = {"de_3x3": r"$3\times3$", "block_9x9": r"$9\times9$"}
    rows = list(csv.DictReader(open(path)))
    lines = [r"\footnotesize", r"\begin{tabular}{rrrrrc}", r"\toprule",
             r"Iter. & $N_i$ & $W_i$ & $W_i/N_i$ & \% of $N$ & Correct \\", r"\midrule"]
    print(f"  {'thế cờ':12s} {'iter':>6s} {'N':>7s} {'W':>8s} {'W/N':>6s} {'tỷ lệ N':>8s} {'chọn đúng':>10s}")
    for pos in correct:
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{label[pos]}, correct move: cell {correct[pos]}}}}} \\")
        its = sorted({int(r["iters"]) for r in rows if r["position"] == pos})
        for it in its:
            rs = [r for r in rows if r["position"] == pos and int(r["iters"]) == it]
            seeds = sorted({r["seed"] for r in rs})
            s0 = [r for r in rs if r["seed"] == seeds[0]]
            tot = sum(int(r["N"]) for r in s0)
            cell = [r for r in s0 if int(r["move"]) == correct[pos]]
            n_ok = sum(1 for sd in seeds if int(next(r for r in rs if r["seed"] == sd)["chosen"]) == correct[pos])
            if cell:
                N, W = int(cell[0]["N"]), float(cell[0]["W"])
                wn, share = (f"{W / N:.3f}" if N else "--"), f"{N / tot:.1%}"
            else:                                   # nước đúng chưa từng được mở rộng (ngân sách quá nhỏ)
                N, W, wn, share = 0, 0.0, "--", "0.0%"
            print(f"  {pos:12s} {it:>6d} {N:>7d} {W:>8.1f} {wn:>6s} {share:>8s} {f'{n_ok}/{len(seeds)}':>10s}")
            lines.append(f"{it} & {N} & {W:.1f} & {wn} & {share.replace('%', chr(92) + '%')} & "
                         f"{n_ok}/{len(seeds)}" + r" \\")
        lines.append(r"\midrule" if pos == "de_3x3" else "")
    lines = [ln for ln in lines if ln != ""] + [r"\bottomrule", r"\end{tabular}"]
    write_tex("t4_root_stats", lines)


# ======================================================================
#  Bảng V – E4: max-N vs max-W/N
# ======================================================================
def table5():
    print("\n=== Bảng V (E4): max-N vs max-W/N ===")
    lines = [r"\footnotesize"]
    path = RAW / "e4.csv"
    if path.exists():
        acc = read_games(path, lambda r: int(parse_config(r["config_a"])["iters"]))
        print("  (a) 9x9, max-N (A) đấu trực tiếp max-W/N (B):")
        lines += [r"\begin{tabular}{lrc}", r"\toprule",
                  r"\multicolumn{3}{l}{(a) $9\times9$: max-$N$ vs.\ max-$W/N$ (score of max-$N$)} \\", r"\midrule",
                  r"Iterations & W/D/L & Score [95\% CI] \\", r"\midrule"]
        for b in sorted(acc):
            print(f"    {b:>6d} it: {wdl(acc[b]):>9s}  {fmt_score(acc[b])}")
            lines.append(f"{b} & {wdl(acc[b])} & {fmt_score(acc[b])}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path)
    path3 = RAW / "e4_3x3.csv"
    if path3.exists():
        err = read_error(path3)
        v = sorted(err)[0]
        print(f"  (b) 3x3, tỷ lệ trạng thái chọn sai ({v}), hai quy tắc chọn trên CÙNG cây:")
        print(f"    {'iter':>6s} {'max-N':>8s} {'max-W/N':>8s} {'khác nhau':>10s}")
        lines += [r"\par\smallskip", r"\begin{tabular}{lrrr}", r"\toprule",
                  r"\multicolumn{4}{l}{(b) $3\times3$: fraction of states with a non-optimal move} \\", r"\midrule",
                  r"Iterations & max-$N$ & max-$W/N$ & Rules differ \\", r"\midrule"]
        for it in sorted(err[v]):
            rs = err[v][it]
            a, b, d = mean(rs, "n_wrong"), mean(rs, "n_wrong_maxWN"), mean(rs, "n_differ")
            print(f"    {it:>6d} {a:>8.4f} {b:>8.4f} {d:>10.1%}")
            lines.append(f"{it} & {a:.4f} & {b:.4f} & {d * 100:.1f}\\%" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path3)
    if len(lines) > 1:
        write_tex("t5_final_move", lines)


# ======================================================================
#  Bảng VI – E5: rollout ngẫu nhiên vs heuristic
# ======================================================================
def table6():
    print("\n=== Bảng VI (E5): rollout heuristic (A) vs ngẫu nhiên (B) ===")
    lines = [r"\footnotesize"]
    path = RAW / "e5.csv"
    if path.exists():
        def key(r):
            cfg = parse_config(r["config_a"])
            return ("iters", int(cfg["iters"])) if "iters" in cfg else ("time", float(cfg["time"]))
        acc = read_games(path, key)
        lines += [r"\begin{tabular}{lcrr}", r"\toprule",
                  r"Budget & Score of heuristic [95\% CI] & \multicolumn{2}{c}{Rollouts/s} \\",
                  r"\cmidrule(lr){3-4}", r" & & Heur. & Random \\", r"\midrule"]
        print(f"  {'ngân sách':>12s} {'W/D/L':>9s}  {'điểm heuristic [CI]':<22s} {'rollout/s H':>11s} {'rollout/s R':>11s}")
        for kind, title in (("iters", "Same iterations"), ("time", "Same time per move")):
            ks = sorted(k for k in acc if k[0] == kind)
            if not ks:
                continue
            lines.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{title}}}}} \\")
            for k in ks:
                a = acc[k]
                lab = f"{k[1]} it" if kind == "iters" else f"{k[1]:g} s"
                ips_a = a["na"] / a["ta"] if a["ta"] else float("nan")
                ips_b = a["nb"] / a["tb"] if a["tb"] else float("nan")
                print(f"  {lab:>12s} {wdl(a):>9s}  {fmt_score(a):<22s} {ips_a:>11,.0f} {ips_b:>11,.0f}")
                lines.append(f"{lab} & {fmt_score(a)} & {ips_a:,.0f} & {ips_b:,.0f}".replace(",", "{,}") + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path)
    path3 = RAW / "e5_3x3.csv"
    if path3.exists():
        err = read_error(path3)
        its = sorted({i for v in err.values() for i in v})
        print("  3x3, tỷ lệ chọn sai:  " + "  ".join(f"{i:>7d}" for i in its))
        lines += [r"\par\smallskip", r"\begin{tabular}{l" + "r" * len(its) + "}", r"\toprule",
                  r"\multicolumn{" + str(len(its) + 1) + r"}{l}{$3\times3$: fraction of states with a non-optimal move} \\",
                  r"\midrule", "Rollout / Iter. & " + " & ".join(map(str, its)) + r" \\", r"\midrule"]
        for v in ("random", "heuristic"):
            if v in err:
                vals = [mean(err[v][i], "n_wrong") for i in its]
                print(f"  {v:>20s}:  " + "  ".join(f"{x:7.4f}" for x in vals))
                lines.append(f"{v.capitalize()} & " + " & ".join(f"{x:.4f}" for x in vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path3)
    if len(lines) > 1:
        write_tex("t6_rollout", lines)


# ======================================================================
#  Bảng VIII – E7: ablation UCT-VP
# ======================================================================
def table8():
    print("\n=== Bảng VIII (E7): ablation, mỗi cấu hình đấu UCT đã tinh chỉnh (in đậm = CI 95% nằm trọn trên 0.5) ===")
    lines = [r"\footnotesize"]
    tuned_path = ROOT / "experiments/configs/e7_tuned.json"
    tuned = json.load(open(tuned_path)) if tuned_path.exists() else None
    if tuned:
        print("  Tham số đã tinh chỉnh: τ = {:.2f}; ".format(tuned["tau"]) +
              "; ".join(f"{k}: c={v['c']}, λ={v['lam']}" for k, v in tuned["configs"].items()))
    path = RAW / "e7.csv"
    if path.exists():
        def key(r):
            cfg = parse_config(r["config_a"])
            b = f"{cfg['iters']} it" if "iters" in cfg else f"{float(cfg['time']):g} s"
            return cfg["name"], b
        acc = read_games(path, key)
        names = [n for n in ("UCT+V", "UCT+P", "UCT-VP") if any(k[0] == n for k in acc)]
        budgets = sorted({b for _, b in acc}, key=lambda b: (b.endswith(" s"), float(b.split()[0])))
        lines += [r"\begin{tabular}{l" + "c" * len(budgets) + "}", r"\toprule",
                  r"vs.\ UCT & " + " & ".join(budgets) + r" \\", r"\midrule"]
        print(f"  {'cấu hình':8s} " + " ".join(f"{b:>18s}" for b in budgets))
        for n in names:
            cells = [fmt_score(acc[(n, b)], compact=True, bold_if_sig=True) if (n, b) in acc else "--"
                     for b in budgets]
            plain = [fmt_score(acc[(n, b)], compact=True) + (" *" if score(acc[(n, b)])[1] > 0.5 else "  ")
                     if (n, b) in acc else "--" for b in budgets]
            print(f"  {n:8s} " + " ".join(f"{c:>18s}" for c in plain))
            lines.append(f"{n} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        print("  (* = có ý nghĩa: cả khoảng tin cậy 95% > 0.5)")
    else:
        skip(path)
    path3 = RAW / "e7_3x3.csv"
    if path3.exists():
        err = read_error(path3)
        c_ref = "1.4"                     # cùng c với E2b/Hình 2 để so sánh trực tiếp được
        pair = [v for v in (f"UCT c={c_ref}", f"UCT+V c={c_ref}") if v in err]
        if pair:
            its = sorted(err[pair[0]])
            print(f"  3x3 (H1), c = {c_ref}, tỷ lệ chọn sai: " + "  ".join(f"{i:>7d}" for i in its))
            lines += [r"\par\smallskip", r"\begin{tabular}{l" + "r" * len(its) + "}", r"\toprule",
                      r"\multicolumn{" + str(len(its) + 1) + r"}{l}{$3\times3$ (H1), $c=" + c_ref +
                      r"$: fraction of states with a non-optimal move} \\", r"\midrule",
                      "Config / Iter. & " + " & ".join(map(str, its)) + r" \\", r"\midrule"]
            for v in pair:
                vals = [mean(err[v][i], "n_wrong") for i in its]
                print(f"  {v:>28s}: " + "  ".join(f"{x:7.4f}" for x in vals))
                lines.append(v.split(" c=")[0] + " & " + " & ".join(f"{x:.4f}" for x in vals) + r" \\")
            lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path3)
    if len(lines) > 1:
        write_tex("t8_ablation", lines)


# ======================================================================
#  Bảng IX – E8: thế cờ chiến thuật + đấu Alpha-Beta
# ======================================================================
def table9():
    print("\n=== Bảng IX (E8): tỷ lệ chọn đúng trên 20 thế cờ chiến thuật 9x9, và đấu Alpha-Beta độ sâu 3 ===")
    lines = [r"\footnotesize"]
    path = RAW / "e8_tactics.csv"
    if path.exists():
        acc = defaultdict(lambda: [0, 0])
        for r in csv.DictReader(open(path)):
            for cat in (r["category"], "all"):
                acc[(r["config"], r["iters"], cat)][0] += int(r["correct"])
                acc[(r["config"], r["iters"], cat)][1] += 1
        pct = lambda k: f"{100 * acc[k][0] / acc[k][1]:.0f}" if acc[k][1] else "--"
        order = ["Alpha-Beta d=2", "Alpha-Beta d=3", "UCT", "UCT+P", "tactics+UCT", "tactics+UCT+P"]
        names = {"Alpha-Beta d=2": r"Alpha-beta, $d=2$", "Alpha-Beta d=3": r"Alpha-beta, $d=3$",
                 "UCT": "UCT", "UCT+P": "UCT+P", "tactics+UCT": "UCT + tactical check",
                 "tactics+UCT+P": "UCT+P + tactical check"}
        lines += [r"\begin{tabular}{lrrrrr}", r"\toprule",
                  r" & \multicolumn{4}{c}{2{,}000 iterations} & 500 it. \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
                  r"Agent & Win-1 & Block-1 & Win-3 & All & All \\", r"\midrule"]
        print(f"  {'tác tử':26s} {'thắng ngay':>10s} {'chặn ngay':>10s} {'thắng 3 nước':>12s} {'tổng 2000':>10s} {'tổng 500':>9s}")
        for c in order:
            hi = "" if c.startswith("Alpha") else "2000"
            vals = [pct((c, hi, k)) for k in ("win1", "block1", "win3", "all")]
            lo = "--" if c.startswith("Alpha") else pct((c, "500", "all"))
            print(f"  {c:26s} {vals[0]:>9s}% {vals[1]:>9s}% {vals[2]:>11s}% {vals[3]:>9s}% {lo + ("%" if lo != "--" else ""):>9s}")
            lines.append(f"{names[c]} & " + " & ".join(vals) + f" & {lo}" + r" \\")
            if c == "Alpha-Beta d=3":
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path)
    path2 = RAW / "e8.csv"
    if path2.exists():
        def key(r):
            cfg = parse_config(r["config_a"])
            return cfg["name"], int(cfg["iters"])
        acc2 = read_games(path2, key)
        lab = {"tactics+UCT+P": "UCT+P + tactical check", "UCT+P": "UCT+P"}
        lines += [r"\par\smallskip", r"\begin{tabular}{lrrc}", r"\toprule",
                  r"MCTS vs.\ alpha-beta ($d=3$) & Iter. & W/D/L & Score [95\% CI] \\", r"\midrule"]
        for (n, it) in sorted(acc2, key=lambda x: (x[0] != "UCT+P", x[1])):
            a = acc2[(n, it)]
            print(f"  {n:16s} {it:>6d} it vs AB d=3: {wdl(a):>8s}  {fmt_score(a)}")
            lines.append(f"{lab.get(n, n)} & {it:,} & {wdl(a)} & {fmt_score(a)}".replace(",", "{,}", 1) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    else:
        skip(path2)
    if len(lines) > 1:
        write_tex("t9_tactics", lines)


if __name__ == "__main__":
    table3()
    table4()
    table5()
    table6()
    table8()
    table9()
    print("\nChép bảng vào báo cáo:  mkdir -p report/tables && cp results/tables/t*.tex report/tables/")
