"""gui.py – Giao diện đồ hoạ (tkinter) để chơi người đấu AI [K51].

Chọn: bàn 3x3, 5x5 hoặc 9x9, loại AI, tham số (iteration / độ sâu), người cầm X hay O.
Chữ trên giao diện để tiếng Anh: Tk trong conda trên WSL thiếu phông tiếng Việt có dấu
(hiện thành "\u1edd"...), tiếng Anh hiển thị đúng trên mọi máy -> an toàn cho buổi demo.
Sau mỗi nước của MCTS, các ô được TÔ MÀU theo số lượt thăm N ở gốc (càng đậm = càng nhiều),
kèm số N và W/N -> nhìn thấy MCTS "nghĩ" gì trước khi chọn (max-N).
Chạy:  python -m tttai.ui.gui

Cấu trúc: phần LOGIC (tao_ai, mau_theo_N, Van) không dùng tkinter -> kiểm thử được bằng pytest;
phần GIAO DIỆN (lớp UngDung) chỉ vẽ và gọi logic.
"""
import math
import tkinter as tk
from tkinter import ttk

from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.agents.evaluation import evaluate
from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.random_agent import RandomAgent
from tttai.agents.rollout import HeuristicRollout, RandomRollout
from tttai.agents.selection import UCT
from tttai.agents.tactical import TacticalMCTSAgent
from tttai.agents.uctvp import MCTSAgentVP, UCTVP
from tttai.game.mnk import MNKState

BAN = {"3x3 (k=3)": (3, 3, 3), "5x5 (k=5)": (5, 5, 5), "9x9 (k=5)": (9, 9, 5)}
# Đo trên bộ 20 thế cờ chiến thuật 9x9 (K36), 2000 iteration, 3 seed:
#   MCTS + tactics + prior 60/60 | MCTS + prior 46/60 | MCTS random 39/60 | MCTS heuristic 25/60
#   Alpha-Beta d=2: 19/20, d=3: 20/20.  Ván thật 9x9: MCTS + tactics + prior 10 000 it vs Alpha-Beta d=3 = 2W/1D/3L.
LOAI_AI = ["MCTS + tactics + prior (best MCTS)", "MCTS (random rollout)", "MCTS (heuristic rollout)",
           "MCTS + prior (UCT+P)", "Alpha-Beta", "Random"]

# Cấu hình UCT+P đã tinh chỉnh ở E7 (experiments/configs/e7_tuned.json, results/raw/e7_tau.json).
# Bảng VIII: thắng UCT đã tinh chỉnh 0.66 [0.56, 0.75] ở 300 iteration, 0.61 [0.51, 0.70] ở 1000.
UCTP_C = 0.25
UCTP_LAM = 2.0
UCTP_TAU = 88.75
KY_HIEU = {1: "X", -1: "O", 0: ""}
KET_QUA = {1: "X wins", -1: "O wins", 0: "Draw"}


# ======================================================================
#  LOGIC (không dùng tkinter)
# ======================================================================
def tao_ai(loai, so_lan, do_sau, c, m):
    """Tạo tác tử AI theo lựa chọn trên giao diện."""
    if "tactics" in loai:                        # cải tiến demo: kiểm tra thắng/chặn ngay trong cây + prior E7
        chon = UCTVP(c=UCTP_C, use_variance=False, lam=UCTP_LAM, tau=UCTP_TAU)
        return TacticalMCTSAgent(chon, RandomRollout(), MaxN(), iterations=so_lan, seed=0)
    if "prior" in loai:                          # phải xét TRƯỚC nhánh "MCTS" bên dưới
        chon = UCTVP(c=UCTP_C, use_variance=False, lam=UCTP_LAM, tau=UCTP_TAU)
        return MCTSAgentVP(chon, RandomRollout(), MaxN(), iterations=so_lan, seed=0)
    if loai.startswith("MCTS"):
        rollout = HeuristicRollout() if "heuristic" in loai else RandomRollout()
        return MCTSAgent(UCT(c), rollout, MaxN(), iterations=so_lan, seed=0)
    if loai == "Alpha-Beta":
        if m == 3:                               # 3x3: duyệt đến lá, chơi hoàn hảo
            return AlphaBetaAgent(ordering="heuristic")
        return AlphaBetaAgent(depth=do_sau, evaluate=evaluate, ordering="eval", radius=1)
    return RandomAgent(seed=0)


def mau_theo_N(N, N_max):
    """Màu nền của ô theo tỷ lệ N / N_max: 0 -> trắng, 1 -> xanh đậm. Trả về chuỗi '#rrggbb'."""
    t = 0.0 if N_max == 0 else N / N_max
    t = math.sqrt(t)                             # căn bậc hai: ô ít lượt thăm vẫn thấy được màu nhạt
    trang, xanh = (255, 255, 255), (37, 125, 224)
    r, g, b = (round(a + (bb - a) * t) for a, bb in zip(trang, xanh))
    return f"#{r:02x}{g:02x}{b:02x}"


class Van:
    """Một ván người đấu AI: giữ bàn cờ, nhận nước của người, gọi AI đi, lưu bảng N ở gốc."""

    def __init__(self, m, n, k, ai, nguoi):
        self.state = MNKState(m, n, k)
        self.ai = ai
        self.nguoi = nguoi                       # +1: người cầm X (đi trước); -1: người cầm O
        self.bang_goc = {}                       # ô -> (N, W) của lần MCTS gần nhất
        self.ai.reset(0)

    def den_luot_nguoi(self):
        return not self.state.is_terminal() and self.state.to_move == self.nguoi

    def nguoi_di(self, o):
        """Người đánh ô `o`. Trả về True nếu hợp lệ."""
        if not self.den_luot_nguoi() or o not in self.state.legal_moves():
            return False
        self.state.play(o)
        self.bang_goc = {}
        return True

    def may_di(self):
        """AI chọn và đánh một nước; trả về (nước, số liệu)."""
        mv = self.ai.select_move(self.state)
        so_lieu = self.ai.last_stats()
        self.bang_goc = {o: (N, W) for o, N, W in so_lieu.get("root", [])}
        self.state.play(mv)
        return mv, so_lieu


# ======================================================================
#  GIAO DIỆN (tkinter)
# ======================================================================
class UngDung:
    O_PX = {3: 120, 5: 90, 9: 56}                # cạnh một ô (pixel) theo kích thước bàn

    def __init__(self, goc):
        self.goc = goc
        goc.title("Tic-Tac-Toe (m,n,k) - Human vs AI")
        self.van = None

        # ---- Khung điều khiển bên trái ----
        dk = ttk.Frame(goc, padding=8)
        dk.grid(row=0, column=0, sticky="n")
        self.bien_ban = tk.StringVar(value="3x3 (k=3)")
        self.bien_ai = tk.StringVar(value=LOAI_AI[0])   # mặc định: MCTS mạnh nhất
        self.bien_lan = tk.IntVar(value=10000)     # 10 000 it: MCTS + tactics ~2 s/nước trên 9x9
        self.bien_sau = tk.IntVar(value=2)
        self.bien_c = tk.DoubleVar(value=1.4)
        self.bien_nguoi = tk.StringVar(value="X")
        self.bien_nhiet = tk.BooleanVar(value=True)

        hang = 0
        for nhan, o_nhap in [
            ("Board", ttk.Combobox(dk, textvariable=self.bien_ban, values=list(BAN),
                                    state="readonly", width=22)),
            ("AI", ttk.Combobox(dk, textvariable=self.bien_ai, values=LOAI_AI,
                                state="readonly", width=32)),
            ("Iterations (MCTS)", ttk.Spinbox(dk, from_=10, to=50000, increment=1000,
                                             textvariable=self.bien_lan, width=10)),
            ("Exploration c (plain MCTS)", ttk.Spinbox(dk, from_=0.1, to=4.0, increment=0.1,
                                             textvariable=self.bien_c, width=10)),
            ("Depth (Alpha-Beta, 5x5/9x9)", ttk.Spinbox(dk, from_=1, to=4,
                                                    textvariable=self.bien_sau, width=10)),
            ("You play", ttk.Combobox(dk, textvariable=self.bien_nguoi, values=["X", "O"],
                                       state="readonly", width=5)),
        ]:
            ttk.Label(dk, text=nhan).grid(row=hang, column=0, sticky="w", pady=2)
            o_nhap.grid(row=hang, column=1, sticky="w", pady=2)
            hang += 1
        ttk.Checkbutton(dk, text="Colour cells by MCTS visit count N", variable=self.bien_nhiet,
                        command=self.ve).grid(row=hang, column=0, columnspan=2, sticky="w")
        ttk.Button(dk, text="New game (apply settings)", command=self.van_moi).grid(
            row=hang + 1, column=0, columnspan=2, pady=8, sticky="ew")
        self.nhan_tt = ttk.Label(dk, text="", wraplength=260, justify="left")
        self.nhan_tt.grid(row=hang + 2, column=0, columnspan=2, sticky="w")

        # ---- Bàn cờ bên phải ----
        self.canvas = tk.Canvas(goc, bg="white", highlightthickness=0)
        self.canvas.grid(row=0, column=1, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self.bam_chuot)

        self.van_moi()

    # ---------------- điều khiển ván ----------------
    def van_moi(self):
        m, n, k = BAN[self.bien_ban.get()]
        ai = tao_ai(self.bien_ai.get(), self.bien_lan.get(), self.bien_sau.get(),
                    self.bien_c.get(), m)
        nguoi = 1 if self.bien_nguoi.get() == "X" else -1
        self.van = Van(m, n, k, ai, nguoi)
        self.o = self.O_PX[m]
        self.canvas.config(width=n * self.o, height=m * self.o)
        self.thong_bao(f"Board {m}x{n}, {k} in a row wins. You play {self.bien_nguoi.get()}.")
        self.ve()
        if not self.van.den_luot_nguoi():
            self.goc.after(100, self.luot_may)   # AI đi trước

    def bam_chuot(self, su_kien):
        if self.van is None:
            return
        r, c = su_kien.y // self.o, su_kien.x // self.o
        if self.van.nguoi_di(r * self.van.state.n + c):
            self.ve()
            if not self.kiem_tra_het_van():
                self.thong_bao("AI is thinking...")
                self.goc.after(50, self.luot_may)   # để giao diện kịp vẽ trước khi AI tính

    def luot_may(self):
        if self.van.state.is_terminal() or self.van.den_luot_nguoi():
            return                               # lệnh hẹn giờ cũ của ván trước -> bỏ qua
        mv, so_lieu = self.van.may_di()
        self.ve()
        if not self.kiem_tra_het_van():
            self.thong_bao(f"AI played cell {mv}  |  {so_lieu.get('nodes', 0):,} nodes/iterations, "
                           f"{so_lieu.get('time', 0):.2f} s. Your turn.")

    def kiem_tra_het_van(self):
        if self.van.state.is_terminal():
            self.thong_bao(f"=== {KET_QUA[self.van.state.winner()]} ===  Press 'New game' to play again.")
            return True
        return False

    def thong_bao(self, chu):
        self.nhan_tt.config(text=chu)

    # ---------------- vẽ ----------------
    def ve(self):
        if self.van is None:
            return
        s, o = self.van.state, self.o
        bang = self.van.bang_goc if self.bien_nhiet.get() else {}
        N_max = max((N for N, _ in bang.values()), default=0)
        self.canvas.delete("all")
        for i in range(s.m * s.n):
            r, c = s.row_col(i)
            x0, y0 = c * o, r * o
            nen = mau_theo_N(bang[i][0], N_max) if i in bang else "white"
            vien = "#d62728" if i == s.last_move else "#888888"
            self.canvas.create_rectangle(x0, y0, x0 + o, y0 + o, fill=nen, outline=vien,
                                         width=3 if i == s.last_move else 1)
            if s.board[i] != 0:
                self.canvas.create_text(x0 + o / 2, y0 + o / 2, text=KY_HIEU[s.board[i]],
                                        font=("Arial", int(o * 0.5), "bold"),
                                        fill="#191919" if s.board[i] == 1 else "#f47230")
            if i in bang:                         # ghi N và W/N nhỏ ở góc dưới ô
                N, W = bang[i]
                chu = f"N={N}\nW/N={W / N:.2f}" if o >= 100 else f"{N}"
                self.canvas.create_text(x0 + o / 2, y0 + o - 4, text=chu, anchor="s",
                                        font=("Arial", 9 if o >= 100 else 7))


def main():
    goc = tk.Tk()
    UngDung(goc)
    goc.mainloop()


if __name__ == "__main__":
    main()