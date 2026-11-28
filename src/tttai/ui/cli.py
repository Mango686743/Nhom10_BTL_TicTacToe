"""cli.py – Chơi trên TERMINAL (Command Line Interface): người đấu với AI.

Dùng để: (1) kiểm thử bằng tay [LT Ch.4]: tự đặt thế cờ "thắng ngay/chặn ngay" xem AI xử lý ra sao;
(2) demo dự phòng nếu gui.py trục trặc.
Chạy:  python -m tttai.ui.cli --agent mcts --iters 2000 --human x
Ý tưởng chính: NGƯỜI CHƠI CŨNG LÀ MỘT AGENT (HumanAgent) -> tái dùng nguyên play_game của arena.
"""
import argparse
import math

from tttai.agents.base import Agent
from tttai.arena import play_game

SYM = {1: "X", -1: "O", 0: "."}
RESULT = {1: "X thắng", -1: "O thắng", 0: "Hòa"}


def print_board(state) -> None:
    """In bàn cờ, bên phải là chỉ số ô (để người chơi biết gõ số nào)."""
    n = state.n
    w = len(str(state.m * n - 1))           # độ rộng cột: 1 ký tự cho 3x3, 2 ký tự cho 9x9
    for r in range(state.m):
        cells = " ".join(SYM[v].rjust(w) for v in state.board[r * n:(r + 1) * n])
        idx = " ".join(str(r * n + c).rjust(w) for c in range(n))
        print(f"  {cells}     {idx}")


class HumanAgent(Agent):
    """Người chơi = agent có select_move là 'hỏi bàn phím'. Không có số liệu -> dùng last_stats mặc định {}."""
    name = "human"

    def select_move(self, state) -> int:
        if state.last_move is None:          # bàn trống (người đi trước): in để biết chỉ số ô
            print_board(state)
        while True:                          # gõ sai thì hỏi lại, không làm sập chương trình
            s = input(f"Lượt {SYM[state.to_move]} – nhập chỉ số ô: ").strip()
            if s.isdigit() and int(s) in state.legal_moves():
                return int(s)
            print(f"  Không hợp lệ. Ô trống: {state.legal_moves()}")


def build_agent(name, iters, seed) -> Agent:
    """Tạo AI theo tên: 'random' hoặc 'mcts' (UCT c=√2, rollout ngẫu nhiên, max-N)."""
    if name == "random":
        from tttai.agents.random_agent import RandomAgent
        return RandomAgent(seed)
    from tttai.agents.final_move import MaxN
    from tttai.agents.mcts import MCTSAgent
    from tttai.agents.rollout import RandomRollout
    from tttai.agents.selection import UCT
    return MCTSAgent(UCT(math.sqrt(2)), RandomRollout(), MaxN(), iterations=iters, seed=seed)


def show_move(state, move, agent) -> None:
    """Hàm on_move truyền cho play_game: in nước vừa đi, bảng gốc của MCTS (nếu có), rồi bàn cờ."""
    print(f"\n-> {agent.name} đánh ô {move}")
    root = agent.last_stats().get("root")    # Human, Random không có "root" -> None
    if root:
        print("   5 nhánh được thăm nhiều nhất ở gốc:")
        for m, N, W in sorted(root, key=lambda x: -x[1])[:5]:
            print(f"     ô {m}: N={N:6d}  W/N={W / N:.3f}")
    print_board(state)


def main() -> None:
    # ---- Đọc tham số dòng lệnh (argparse: "--iters 2000" -> a.iters = 2000) ----
    p = argparse.ArgumentParser(description="Chơi Tic-Tac-Toe (m,n,k) với AI trên terminal")
    p.add_argument("--m", type=int, default=3)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--agent", choices=["random", "mcts"], default="mcts")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--human", choices=["x", "o"], default="x", help="người cầm X (đi trước) hay O")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    ai = build_agent(a.agent, a.iters, a.seed)
    human = HumanAgent()
    x, o = (human, ai) if a.human == "x" else (ai, human)

    print(f"Bàn {a.m}x{a.n}, {a.k} quân liên tiếp để thắng | X: {x.name} | O: {o.name}")

    r = play_game(x, o, a.m, a.n, a.k, on_move=show_move)
    print(f"\n=== {RESULT[r['winner']]} === Các nước: {r['moves']}")


if __name__ == "__main__":     # chỉ chạy main() khi chạy trực tiếp (python -m ...), không chạy khi bị import
    main()
