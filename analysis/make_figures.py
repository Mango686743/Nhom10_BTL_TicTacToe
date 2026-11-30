"""make_figures.py – K32: sinh hình cho báo cáo từ CSV trong results/raw/ -> results/figures/ (PDF + PNG).

Chạy ở gốc repo:  python analysis/make_figures.py
  - Hình 2 (E2b, RQ2): tỷ lệ trạng thái 3x3 chọn sai theo iteration (trục log).       <- results/raw/e2b.csv (của A)
  - Hình 3 (E3, RQ3) : tỷ lệ điểm theo iteration (trục log), mỗi c một đường,
                       thanh sai số = khoảng tin cậy Wilson 95% [KTN 5.5].            <- results/raw/e3.csv
  - Hình 3b (E3 phần 3x3, phụ): tỷ lệ chọn sai theo iteration, mỗi c một đường.       <- results/raw/e3_3x3.csv
File nào chưa có thì bỏ qua hình đó (in lý do), không dừng cả script.
Mỗi hình in kèm BẢNG SỐ LIỆU đã vẽ ra màn hình -> đối chiếu được hình với dữ liệu.

Kích thước: rộng đúng 1 cột IEEE (3.5 in ≈ 8.9 cm), chữ 8 pt ≈ cỡ chữ của bài [LT 8.4].
Màu: 4 màu phân loại đã kiểm tra phân biệt được cả với người mù màu; mỗi đường có thêm KÝ HIỆU và KIỂU NÉT riêng
-> vẫn đọc được khi in đen trắng. Chép PDF sang report/figures/ để \\includegraphics trong main.tex.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # vẽ ra file, không cần màn hình (chạy được trên WSL)
import matplotlib.pyplot as plt          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
OUT = ROOT / "results/figures"

COL_WIDTH_IN = 3.5                       # 1 cột IEEE
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # thứ tự cố định, không xoay vòng
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]
TEXT, GRID = "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "text.color": TEXT,
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "pdf.fonttype": 42,                  # nhúng font dạng TrueType: IEEE PDF eXpress chấp nhận
})


# ======================================================================
#  Tiện ích
# ======================================================================
def wilson(p, n, z=1.96):
    """Khoảng tin cậy Wilson 95% cho tỷ lệ p trên n ván [KTN 5.5]. Trả về (thấp, cao)."""
    if n == 0:
        return float("nan"), float("nan")
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def parse_config(s):
    """'c=0.5;iters=100;rollout=random;final=maxN' -> {'c': '0.5', 'iters': '100', ...}"""
    return dict(kv.split("=", 1) for kv in s.split(";") if "=" in kv)


def style_axes(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  -> {OUT / name}.pdf (+ .png để xem nhanh)")


def load_error_csv(path):
    """Đọc CSV tỷ lệ chọn sai. Chấp nhận 2 dạng cột: (iters, error_rate) hoặc (iters, n_wrong, n_states);
    cột 'variant' nếu có dùng để tách đường. Trả về {variant: {iters: [tỷ lệ của từng seed]}}."""
    data = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "iters" not in cols or not ({"error_rate"} <= set(cols) or {"n_wrong", "n_states"} <= set(cols)):
            raise ValueError(f"{path.name}: cần cột 'iters' và ('error_rate' hoặc 'n_wrong','n_states'); "
                             f"file đang có: {cols}")
        for r in reader:
            rate = float(r["error_rate"]) if r.get("error_rate") not in (None, "") \
                else int(r["n_wrong"]) / int(r["n_states"])
            data[r.get("variant", "UCT")][int(r["iters"])].append(rate)
    return data


def plot_error_lines(data, name, legend_title=None, order=None):
    """Tỷ lệ chọn sai (trung bình các seed) theo iteration, thanh sai số = min–max giữa các seed."""
    variants = order or sorted(data)
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.3))
    print(f"  {'variant':>10s} " + " ".join(f"{i:>8d}" for i in sorted({i for v in data.values() for i in v})))
    for idx, v in enumerate(variants):
        its = sorted(data[v])
        mean = [sum(data[v][i]) / len(data[v][i]) for i in its]
        lo = [m - min(data[v][i]) for m, i in zip(mean, its)]
        hi = [max(data[v][i]) - m for m, i in zip(mean, its)]
        print(f"  {v:>10s} " + " ".join(f"{m:8.4f}" for m in mean))
        ax.errorbar(its, mean, yerr=[lo, hi], color=SERIES[idx % 4], marker=MARKERS[idx % 4],
                    linestyle=LINESTYLES[idx % 4], linewidth=1.2, markersize=4, capsize=2,
                    elinewidth=0.7, label=v)
    all_its = sorted({i for v in data.values() for i in v})
    ax.set_xscale("log")
    ax.set_xticks(all_its)
    ax.set_xticklabels([str(i) for i in all_its])
    ax.minorticks_off()
    ax.set_xlabel("Iterations per move (log scale)")
    ax.set_ylabel("Fraction of states with\na non-optimal move")
    ax.set_ylim(bottom=0)
    style_axes(ax)
    if len(variants) > 1:
        ax.legend(title=legend_title, frameon=False)
    save(fig, name)


# ======================================================================
#  Hình 2 – E2b
# ======================================================================
def fig2():
    print("\n=== Hình 2 (E2b): tỷ lệ chọn sai trên 3x3 theo iteration ===")
    path = RAW / "e2b.csv"
    if not path.exists():
        print(f"  BỎ QUA: chưa có {path}. Nếu file E2b của A ở chỗ khác hoặc tên khác, sửa biến 'path' trong fig2().")
        return
    try:
        data = load_error_csv(path)
    except ValueError as e:
        print("  BỎ QUA:", e)
        return
    plot_error_lines(data, "fig2_never_lose")


# ======================================================================
#  Hình 3 – E3 (9x9)
# ======================================================================
def fig3():
    print("\n=== Hình 3 (E3): tỷ lệ điểm theo iteration, mỗi c một đường (9x9) ===")
    path = RAW / "e3.csv"
    if not path.exists():
        print(f"  BỎ QUA: chưa có {path}")
        return
    acc = defaultdict(lambda: [0, 0, 0])                 # (c, iters) -> [W, D, L]
    opp = set()
    with open(path) as f:
        for r in csv.DictReader(f):
            cfg = parse_config(r["config_a"])
            key = (float(cfg["c"]), int(cfg["iters"]))
            acc[key][{"win": 0, "draw": 1, "loss": 2}[r["result_a"]]] += 1
            opp.add(r["config_b"])
    cs = sorted({c for c, _ in acc})
    its = sorted({i for _, i in acc})
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.4))
    print(f"  đối thủ: {', '.join(sorted(opp))}")
    print(f"  {'c':>5s} " + " ".join(f"{i:>17d}" for i in its))
    for idx, c in enumerate(cs):
        sc, lo, hi, cells = [], [], [], []
        for i in its:
            w, d, l = acc[(c, i)]
            n = w + d + l
            p = (w + 0.5 * d) / n
            a, b = wilson(p, n)
            sc.append(p); lo.append(p - a); hi.append(b - p)
            cells.append(f"{p:.2f} [{a:.2f},{b:.2f}]")
        print(f"  {c:>5} " + " ".join(f"{x:>17s}" for x in cells))
        ax.errorbar(its, sc, yerr=[lo, hi], color=SERIES[idx % 4], marker=MARKERS[idx % 4],
                    linestyle=LINESTYLES[idx % 4], linewidth=1.2, markersize=4, capsize=2,
                    elinewidth=0.7, label=f"$c={c}$")
    ax.axhline(0.5, color="#888888", linewidth=0.6, linestyle=(0, (2, 2)))
    ax.text(its[0], 0.52, "equal strength", fontsize=6, color="#666666", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(its)
    ax.set_xticklabels([str(i) for i in its])
    ax.minorticks_off()
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Iterations per move (log scale)")
    ax.set_ylabel("Score vs. fixed opponent")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "fig3_c_iters")


def fig3b():
    print("\n=== Hình 3b (E3 phần 3x3, phụ): tỷ lệ chọn sai theo iteration, mỗi c một đường ===")
    path = RAW / "e3_3x3.csv"
    if not path.exists():
        print(f"  BỎ QUA: chưa có {path} (chạy: python experiments/e3_c_iters.py --part3x3)")
        return
    data = load_error_csv(path)
    order = sorted(data, key=lambda v: float(v.split("=")[1]))
    data = {f"$c={v.split('=')[1]}$": data[v] for v in order}       # nhãn chú giải giống Hình 3
    plot_error_lines(data, "fig3b_c_3x3", order=list(data))


if __name__ == "__main__":
    fig2()
    fig3()
    fig3b()
    print("\nChép hình vào báo cáo:  cp results/figures/*.pdf report/figures/")
