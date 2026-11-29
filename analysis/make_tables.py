"""Sinh bảng LaTeX cho báo cáo từ các CSV thí nghiệm.

Bảng I  (RQ1): số nút Minimax vs Alpha-Beta          <- e1_nodes.csv
Bảng II (RQ2): MCTS trên 3x3, đấu và vét cạn         <- e2a_matches.csv, e2b_summary*.csv

Chạy:  python analysis/make_tables.py --raw results/raw_A --out results/tables
Ghi:   <out>/t1_nodes.tex, <out>/t2_never_lose.tex
"""
import argparse
import csv
import glob
from collections import defaultdict
from pathlib import Path
from statistics import mean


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="results/raw_A", help="thư mục chứa CSV")
    p.add_argument("--out", default="results/tables", help="thư mục ghi .tex")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    bang_1(args.raw, args.out)
    bang_2(args.raw, args.out)


if __name__ == "__main__":
    main()