"""Sinh bảng LaTeX cho báo cáo từ các CSV thí nghiệm.

Bảng I  (RQ1): số nút Minimax vs Alpha-Beta          <- e1_nodes.csv
Bảng II (RQ2): MCTS trên 3x3, đấu và vét cạn         <- e2a_matches.csv, e2b_summary*.csv
Bảng III (RQ3): W/D/L theo c ở 1000 và 5000 iteration <- e3.csv          (của B)
Bảng IV (RQ4): W, N, W/N ở gốc, thế cờ của đề         <- e0.csv          (của B)
Bảng V  (RQ4): max-N đấu max-W/N trên 9x9             <- e4.csv          (của B)
Bảng VI (RQ5): rollout heuristic đấu ngẫu nhiên       <- e5.csv          (của B)
Bảng VII (RQ6): V2-V4 đấu V1 trên 9x9                 <- e6_match9_*.csv, e6_best_c.csv
Bảng VII-b (RQ6): nước sai của V1-V4 ở 1000-5000 it   <- e6_curve_*.csv

Chạy:  python analysis/make_tables.py --raw results/raw_A --raw-b results/raw --out results/tables
  --raw   : thư mục CSV của A (E1, E2, E6)
  --raw-b : thư mục CSV của B (E0, E3, E4, E5)
Ghi:   <out>/t1_nodes.tex ... <out>/t7b_variants_tail.tex
"""
import argparse
import csv
import glob
import sys                                   # dòng mới
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, "experiments")            # dòng mới
from common import wilson                    # noqa: E402  (khoảng tin cậy Wilson 95%)


def doc_csv(duong_dan):
    """Đọc một file CSV thành danh sách dict (mỗi dòng một dict)."""
    with open(duong_dan, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def so(x):
    """Viết số nguyên có dấu phẩy ngăn hàng nghìn: 549946 -> 549,946."""
    return f"{round(x):,}"


def ghi_bang(duong_dan, cot, cac_dong):
    """Ghi một bảng LaTeX (chỉ phần tabular) dùng booktabs."""
    dong_lenh = [r"\begin{tabular}{" + cot + "}", r"\toprule"]
    dong_lenh.append(cac_dong[0] + r" \\")
    dong_lenh.append(r"\midrule")
    for d in cac_dong[1:]:
        dong_lenh.append(d + r" \\")
    dong_lenh.append(r"\bottomrule")
    dong_lenh.append(r"\end{tabular}")
    Path(duong_dan).write_text("\n".join(dong_lenh) + "\n", encoding="utf-8")
    print(f"Đã ghi {duong_dan}")


# ---------------------------------------------------------------- Bảng I
def bang_1(raw, out):
    rows = doc_csv(Path(raw) / "e1_nodes.csv")

    # Gom số nút theo (bàn, độ sâu, thuật toán); gom giá trị theo (bàn, độ sâu, thế cờ).
    nut = defaultdict(list)
    gia_tri = defaultdict(set)
    for r in rows:
        nut[(r["board"], r["depth"], r["algo"])].append(int(r["nodes"]))
        gia_tri[(r["board"], r["depth"], r["position_id"])].add(float(r["value"]))

    # Kiểm tra: mọi thuật toán phải cho CÙNG giá trị trên cùng một thế cờ.
    sai = [k for k, v in gia_tri.items() if len(v) > 1]
    if sai:
        raise ValueError(f"Các thuật toán cho giá trị khác nhau ở {sai[:5]}")

    cac_dong = [r"Board & $d$ & Minimax & AB & AB-ord & Ratio"]
    cau_hinh = [("3x3", "full", "ab_heuristic")] + \
               [("9x9", str(d), "ab_eval") for d in (1, 2, 3, 4)]
    for bang, sau, ab_tot in cau_hinh:
        mm = mean(nut[(bang, sau, "minimax")])
        ab = mean(nut[(bang, sau, "ab_natural")])
        tot = mean(nut[(bang, sau, ab_tot)])
        ten_bang = r"$3\times3$" if bang == "3x3" else r"$9\times9$"
        cac_dong.append(f"{ten_bang} & {sau} & {so(mm)} & {so(ab)} & {so(tot)}"
                        f" & {100 * tot / mm:.2f}\\%")

    ghi_bang(Path(out) / "t1_nodes.tex", "llrrrr", cac_dong)


# ---------------------------------------------------------------- Bảng II
def bang_2(raw, out):
    # E2a: đếm thắng/hòa/thua theo exp_id, ví dụ "E2a_perfect_2000".
    dem = defaultdict(lambda: {"win": 0, "draw": 0, "loss": 0})
    for r in doc_csv(Path(raw) / "e2a_matches.csv"):
        dem[r["exp_id"]][r["result_a"]] += 1

    # E2b: số trạng thái MCTS chọn nước làm thua, mỗi seed một file.
    n_lose = defaultdict(list)
    for f in sorted(glob.glob(str(Path(raw) / "e2b_summary*.csv"))):
        for r in doc_csv(f):
            n_lose[int(r["iterations"])].append(int(r["n_lose"]))

    cac_iters = sorted({int(k.split("_")[-1]) for k in dem})
    cac_dong = [r"Iterations & vs.\ perfect & vs.\ random & Losing states"]
    for it in cac_iters:
        p = dem[f"E2a_perfect_{it}"]
        q = dem[f"E2a_random_{it}"]
        ds = n_lose[it]
        cot_e2b = f"{mean(ds):.1f} [{min(ds)}--{max(ds)}]"
        cac_dong.append(f"{so(it)} & {p['win']}/{p['draw']}/{p['loss']}"
                        f" & {q['win']}/{q['draw']}/{q['loss']} & {cot_e2b}")

    ghi_bang(Path(out) / "t2_never_lose.tex", "rccc", cac_dong)


# ---------------------------------------------------------------- tiện ích cho Bảng III-VII
def cau_hinh(chuoi):
    """Chuỗi cấu hình của B 'c=0.5;iters=100;...' -> dict {'c': '0.5', 'iters': '100', ...}."""
    return dict(cap.split("=", 1) for cap in chuoi.split(";") if "=" in cap)


def wdl(rows):
    """Đếm thắng/hòa/thua của bên A trong một nhóm ván; trả về (w, d, l)."""
    w = sum(r["result_a"] == "win" for r in rows)
    d = sum(r["result_a"] == "draw" for r in rows)
    return w, d, len(rows) - w - d


def diem_ci(w, d, l):
    """Tỷ lệ điểm (hòa = 1/2) kèm khoảng tin cậy Wilson 95%, dạng '0.82 [0.69, 0.90]'."""
    n = w + d + l
    p = (w + 0.5 * d) / n
    thap, cao = wilson(p, n)
    return f"{p:.2f} [{thap:.2f}, {cao:.2f}]"


# ---------------------------------------------------------------- Bảng III
def bang_3(raw_b, out):
    nhom = defaultdict(list)                   # (c, iters) -> các ván
    for r in doc_csv(Path(raw_b) / "e3.csv"):
        ch = cau_hinh(r["config_a"])
        nhom[(float(ch["c"]), int(ch["iters"]))].append(r)
    cac_c = sorted({c for c, _ in nhom})
    cac_dong = [r"$c$ & 1{,}000 it.\ (W/D/L) & 5{,}000 it.\ (W/D/L)"]
    for c in cac_c:
        o = []
        for it in (1000, 5000):
            w, d, l = wdl(nhom[(c, it)])
            o.append(f"{w}/{d}/{l}")
        cac_dong.append(f"{c} & {o[0]} & {o[1]}")
    ghi_bang(Path(out) / "t3_c_iters.tex", "rcc", cac_dong)


# ---------------------------------------------------------------- Bảng IV
def bang_4(raw_b, out):
    rows = [r for r in doc_csv(Path(raw_b) / "e0.csv")
            if r["position"] == "de_3x3" and r["seed"] == "0"]
    cac_it = sorted({int(r["iters"]) for r in rows})
    bang = {(int(r["iters"]), int(r["move"])): r for r in rows}
    cac_o = sorted({int(r["move"]) for r in rows})
    tieu_de = "Move & " + " & ".join(f"$N$ & $W/N$" for _ in cac_it)
    nhom = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{so(it)} it.}}" for it in cac_it)
    cac_dong = [nhom + r" \\" + "\n" + tieu_de]
    for o in cac_o:
        o_le = []
        for it in cac_it:
            r = bang.get((it, o))
            o_le.append(f"{r['N']} & {float(r['W']) / int(r['N']):.3f}" if r else "-- & --")
        cac_dong.append(f"{o} & " + " & ".join(o_le))
    ghi_bang(Path(out) / "t4_root_stats.tex", "r" + "rr" * len(cac_it), cac_dong)


# ---------------------------------------------------------------- Bảng V
def bang_5(raw_b, out):
    nhom = defaultdict(list)
    for r in doc_csv(Path(raw_b) / "e4.csv"):
        nhom[int(cau_hinh(r["config_a"])["iters"])].append(r)
    cac_dong = [r"Iterations & W/D/L & Score"]
    for it in sorted(nhom):
        w, d, l = wdl(nhom[it])
        cac_dong.append(f"{so(it)} & {w}/{d}/{l} & {diem_ci(w, d, l)}")
    ghi_bang(Path(out) / "t5_final_move.tex", "rcc", cac_dong)


# ---------------------------------------------------------------- Bảng VI
def bang_6(raw_b, out):
    nhom = defaultdict(list)                   # ("it", 200) hoặc ("time", 0.5) -> các ván
    for r in doc_csv(Path(raw_b) / "e5.csv"):
        ch = cau_hinh(r["config_a"])
        khoa = ("it", int(ch["iters"])) if "iters" in ch else ("time", float(ch["time"]))
        nhom[khoa].append(r)
    cac_dong = [r"Budget & W/D/L & Score & Rollouts/s (H/R)"]
    for khoa in sorted(nhom):
        rows = nhom[khoa]
        w, d, l = wdl(rows)
        toc_a = sum(int(r["nodes_a"]) for r in rows) / sum(float(r["time_a"]) for r in rows)
        toc_b = sum(int(r["nodes_b"]) for r in rows) / sum(float(r["time_b"]) for r in rows)
        ngan_sach = f"{so(khoa[1])} it" if khoa[0] == "it" else f"{khoa[1]} s"
        cac_dong.append(f"{ngan_sach} & {w}/{d}/{l} & {diem_ci(w, d, l)}"
                        f" & {so(toc_a)}/{so(toc_b)}")
    ghi_bang(Path(out) / "t6_rollout.tex", "lccc", cac_dong)


# ---------------------------------------------------------------- Bảng VII
def bang_7(raw, out):
    c_star = {r["variant"]: r["c_star"] for r in doc_csv(Path(raw) / "e6_best_c.csv")}
    cac_dong = [r"Variant & $c^\ast$ & W/D/L vs.\ V1 & Score"]
    for f in sorted(glob.glob(str(Path(raw) / "e6_match9_V*.csv"))):
        ten = Path(f).stem.split("_")[-1]            # "e6_match9_V2" -> "V2"
        w, d, l = wdl(doc_csv(f))
        cac_dong.append(f"{ten} & {c_star[ten]} & {w}/{d}/{l} & {diem_ci(w, d, l)}")
    ghi_bang(Path(out) / "t7_variants.tex", "lccc", cac_dong)


# ---------------------------------------------------------------- Bảng VII-b (đuôi của Hình 4)
def bang_7b(raw, out, cac_it=(1000, 2000, 5000)):
    """Số nước sai ở nhiều iteration, CỘNG qua các seed, dạng thua/lỡ thắng.
    Hình 4 dùng trục tuyến tính nên phần đuôi (vài trạng thái) không nhìn thấy -> cần bảng này."""
    cac_dong = ["Variant & " + " & ".join(f"{so(it)} it" for it in cac_it)]
    for f in sorted(glob.glob(str(Path(raw) / "e6_curve_V*.csv"))):
        rows = doc_csv(f)
        o = []
        for it in cac_it:
            nhom = [r for r in rows if int(r["iterations"]) == it]
            thua = sum(int(r["n_lose"]) for r in nhom)
            lo = sum(int(r["n_miss"]) for r in nhom)
            o.append(f"{thua}/{lo}")
        cac_dong.append(f"{rows[0]['variant']} & " + " & ".join(o))
    ghi_bang(Path(out) / "t7b_variants_tail.tex", "l" + "c" * len(cac_it), cac_dong)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="results/raw_A", help="thư mục CSV của A (E1, E2, E6)")
    p.add_argument("--raw-b", default="results/raw", help="thư mục CSV của B (E0, E3-E5)")
    p.add_argument("--out", default="results/tables", help="thư mục ghi .tex")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    bang_1(args.raw, args.out)
    bang_2(args.raw, args.out)
    bang_3(args.raw_b, args.out)
    bang_4(args.raw_b, args.out)
    bang_5(args.raw_b, args.out)
    bang_6(args.raw_b, args.out)
    bang_7(args.raw, args.out)
    bang_7b(args.raw, args.out)


if __name__ == "__main__":
    main()