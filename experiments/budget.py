"""K20: ước lượng ngân sách thời gian chạy E0-E7 trên CHÍNH máy đang chạy script.

Chạy:  python experiments/budget.py            (khoảng 1-2 phút)
Ghi:   docs/budget_<tên máy>.md

Bước 1 - hiệu chỉnh: chơi vài ván thật để đo
  - tốc độ MCTS (iteration/giây) trên 3x3 và 9x9,
  - số nước một bên MCTS đi trong một ván 9x9 (đấu với MCTS chuẩn).
Bước 2 - tính: mỗi thí nghiệm = tổng số iteration (hoặc số giây) cần chạy,
  đổi ra giờ, chia cho số tiến trình chạy song song.
Công thức [LT 5.3]: T = số ván x số nước MCTS/ván x iteration/nước / tốc độ.
"""
import os
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import play_game, random_opening

ITERS_HIEU_CHINH = 1000
SO_TRANG_THAI_3X3 = 2423 + 2097          # số trạng thái chưa kết thúc [KTN 9.7]
ITERS_DOI_THU_E3 = 1000                  # MCTS chuẩn: UCT c=1.4, 1000 it, rollout ngẫu nhiên


def mcts(iters, seed):
    return MCTSAgent(UCT(), RandomRollout(), MaxN(), iterations=iters, seed=seed)


def hieu_chinh():
    """Chơi vài ván thật, trả về (tốc độ 3x3, tốc độ 9x9, số nước MCTS/ván 9x9)."""
    # 3x3: MCTS đấu Alpha-Beta hoàn hảo, 6 ván đổi màu
    tong_it = tong_gio = 0.0
    for g in range(6):
        a = mcts(ITERS_HIEU_CHINH, g)
        b = AlphaBetaAgent(ordering="heuristic", seed=g)
        x, o = (a, b) if g % 2 == 0 else (b, a)
        r = play_game(x, o, 3, 3, 3)
        if g % 2 == 0:
            tong_it += r["nodes_x"]; tong_gio += r["time_x"]
        else:
            tong_it += r["nodes_o"]; tong_gio += r["time_o"]
    toc_do_3 = tong_it / tong_gio

    # 9x9: MCTS đấu MCTS chuẩn (đối thủ cố định của E3, docs/decisions.md D1), 4 ván đổi màu
    tong_it = tong_gio = 0.0
    tong_nuoc = 0
    for g in range(4):
        a = mcts(ITERS_HIEU_CHINH, 100 + g)
        b = mcts(ITERS_HIEU_CHINH, 200 + g)
        opening = random_opening(9, 9, random.Random(g // 2))
        r = play_game(a, b, 9, 9, 5, opening)
        tong_it += r["nodes_x"] + r["nodes_o"]
        tong_gio += r["time_x"] + r["time_o"]
        tong_nuoc += len(r["moves"]) - len(opening)
    toc_do_9 = tong_it / tong_gio
    nuoc_9 = tong_nuoc / 4 / 2          # số nước của MỘT bên trong một ván
    return toc_do_3, toc_do_9, nuoc_9


def danh_sach_cong_viec(nuoc_9):
    """Mỗi dòng: (thí nghiệm, mô tả, bàn, tổng iteration MCTS, số giây cố định thêm).
    Tham số lấy từ LT Chương 6-7. Ván MCTS-đấu-MCTS: cả hai bên đều tốn iteration."""
    nuoc_3 = 4.5                         # 3x3: MCTS đi 4 hoặc 5 nước mỗi ván
    S = SO_TRANG_THAI_3X3
    luoi_iter = [100, 200, 500, 1000, 2000, 5000]
    cv = []

    cv.append(("E0", "Bảng W,N,W/N ở gốc (3 seed x 100/1k/10k)", "3x3", 3 * 11100, 0))
    cv.append(("E0", "Như trên, 1 thế cờ 9x9", "9x9", 3 * 11100, 0))
    cv.append(("E1", "Số nút Minimax/AB (không có MCTS)", "-", 0, 15 * 60))
    cv.append(("E2a", "MCTS 100/500/1000 it vs hoàn hảo + Random, 100 ván mỗi cặp",
               "3x3", 2 * 100 * nuoc_3 * (100 + 500 + 1000), 0))
    cv.append(("E2b", "Vét cạn 4520 trạng thái x {10..500} x 5 seed",
               "3x3", S * (10 + 20 + 50 + 100 + 200 + 500) * 5, 0))
    cv.append(("E3", "4 c x {100..5000} x 50 ván vs MCTS chuẩn (1000 it)",
               "9x9", 4 * 50 * nuoc_9 * (sum(luoi_iter) + len(luoi_iter) * ITERS_DOI_THU_E3), 0))
    cv.append(("E3", "Tỷ lệ chọn sai 3x3: 4 c x {100..5000} x 1 seed",
               "3x3", 4 * S * sum(luoi_iter), 0))
    cv.append(("E4", "Tỷ lệ chọn sai 3x3: 2 quy tắc x {10..200}",
               "3x3", 2 * S * (10 + 20 + 50 + 100 + 200), 0))
    cv.append(("E4", "max-N vs max-W/N, {100,300,1000} x 100 ván",
               "9x9", 100 * 2 * nuoc_9 * (100 + 300 + 1000), 0))
    cv.append(("E5", "Rollout: cùng iteration {200,1000,3000} x 100 ván",
               "9x9", 100 * 2 * nuoc_9 * (200 + 1000 + 3000), 0))
    cv.append(("E5", "Rollout: cùng thời gian 0.5 s và 1.0 s x 100 ván",
               "9x9", 0, 100 * 2 * nuoc_9 * (0.5 + 1.0)))
    cv.append(("E6", "Tinh chỉnh c: 4 biến thể x 7 c x {100,300}",
               "3x3", 4 * 7 * S * (100 + 300), 0))
    cv.append(("E6", "Đường chọn sai 3x3: 4 biến thể x {10..500}",
               "3x3", 4 * S * (10 + 20 + 50 + 100 + 200 + 500), 0))
    cv.append(("E6", "V2-V4 vs V1 ở 1000 it x 100 ván",
               "9x9", 3 * 100 * 2 * nuoc_9 * 1000, 0))
    cv.append(("E7", "Tinh chỉnh: 40 tổ hợp (c, lambda) x 20 ván ở 300 it",
               "9x9", 40 * 20 * 2 * nuoc_9 * 300, 0))
    cv.append(("E7", "Ablation: 3 cấu hình vs UCT, {300,1000,3000} x 100 ván",
               "9x9", 3 * 100 * 2 * nuoc_9 * (300 + 1000 + 3000), 0))
    cv.append(("E7", "Ablation 3x3: 2 cấu hình x {10..500} x 5 seed",
               "3x3", 2 * S * (10 + 20 + 50 + 100 + 200 + 500) * 5, 0))
    cv.append(("E7", "Bộ chiến thuật 20 thế cờ x 4 cấu hình x {100..3000} x 5 seed",
               "9x9", 20 * 4 * (100 + 300 + 1000 + 3000) * 5, 0))
    cv.append(("E7", "Cùng thời gian 1 s, 3 cấu hình x 100 ván",
               "9x9", 0, 3 * 100 * 2 * nuoc_9 * 1.0))
    return cv


def main():
    may = platform.node() or "may"
    so_nhan = os.cpu_count() or 1
    tien_trinh = max(1, so_nhan // 2)    # an toàn: dùng nửa số nhân logic

    print("Đang hiệu chỉnh (chơi 10 ván thật)...")
    t0 = time.perf_counter()
    toc_do_3, toc_do_9, nuoc_9 = hieu_chinh()
    print(f"  xong sau {time.perf_counter() - t0:.0f} s")

    dong = []
    tong_gio = 0.0
    for exp, mo_ta, ban, it, giay_them in danh_sach_cong_viec(nuoc_9):
        toc_do = toc_do_3 if ban == "3x3" else toc_do_9
        giay = (it / toc_do if it else 0) + giay_them
        gio = giay / 3600
        tong_gio += gio
        dong.append(f"| {exp} | {mo_ta} | {ban} | {it / 1e6:,.1f} | {gio:,.2f} |")

    ket_qua = [
        f"# Ngân sách thực nghiệm – máy `{may}`",
        "",
        f"- CPU: {platform.processor() or '?'}; {so_nhan} nhân logic; "
        f"chạy song song {tien_trinh} tiến trình",
        f"- Tốc độ MCTS (UCT, rollout ngẫu nhiên): 3x3 = {toc_do_3:,.0f} it/s; "
        f"9x9 = {toc_do_9:,.0f} it/s",
        f"- Số nước của một bên MCTS trong một ván 9x9 (MCTS vs MCTS): {nuoc_9:.1f}",
        "",
        "| TN | Mô tả | Bàn | Triệu iteration | Giờ (1 tiến trình) |",
        "|---|---|---|---|---|",
        *dong,
        "",
        f"**Tổng: {tong_gio:,.1f} giờ trên 1 tiến trình "
        f"≈ {tong_gio / tien_trinh:,.1f} giờ khi chạy {tien_trinh} tiến trình song song.**",
    ]
    out = Path(f"docs/budget_{may}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ket_qua), encoding="utf-8")
    print("\n".join(ket_qua))
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()