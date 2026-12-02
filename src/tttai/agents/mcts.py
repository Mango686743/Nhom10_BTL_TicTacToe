"""mcts.py – Thân máy MCTS: lớp Node (một nút trên cây) và MCTSAgent (vòng lặp 4 bước).

Mỗi lần arena gọi select_move(state):
  - tạo MỘT cây mới, gốc = thế cờ hiện tại;
  - lặp nhiều vòng, mỗi vòng = một ván ảo trên BẢN SAO bàn cờ, gồm 4 bước:
      (1) Selection   – đi xuống cây theo điểm cao nhất (selection.py)
      (2) Expansion   – thêm 1 nút con mới
      (3) Simulation  – chơi tiếp đến hết ván (rollout.py)
      (4) Backprop    – cộng N, W dọc đường từ nút mới lên gốc
  - xong thì chọn nước cuối từ các con của gốc (final_move.py).
Các chiến lược được TRUYỀN VÀO qua __init__ (Strategy pattern [LT 3.1]),
nên file này KHÔNG import selection.py / rollout.py / final_move.py (tránh import vòng).
"""
import math
import random
import time

from tttai.agents.base import Agent
from tttai.game.mnk import MNKState


class Node:
    """Một nút trên cây MCTS = một thế cờ, tạo ra bằng cách đánh `move` từ nút cha.

    move              : nước dẫn từ cha vào nút này (gốc: None)
    parent            : nút cha (gốc: None) -> backprop dùng để đi ngược lên gốc
    children          : các nút con ĐÃ mở rộng
    untried_moves     : nước hợp lệ CHƯA mở rộng thành con (expansion lấy ra từ đây)
    player_just_moved : người vừa đánh `move` (+1/-1); W tính theo góc nhìn người này (quy ước 5)
    N, W              : số lượt thăm, tổng điểm 1/0.5/0 (quy ước 4)
    W2, prior         : tổng bình phương điểm, điểm heuristic – chưa dùng, có sẵn cho bonus UCT-VP
    """

    def __init__(self, move, parent, untried_moves, player_just_moved):
        self.move = move
        self.parent = parent
        self.untried_moves = untried_moves
        self.player_just_moved = player_just_moved
        self.children = []      # phải có `self.` thì mới là thuộc tính của nút;
        self.N = 0              # thiếu `self.` chỉ là biến tạm, mất khi __init__ chạy xong
        self.W = 0.0
        self.W2 = 0.0
        self.prior = 0.0


class MCTSAgent(Agent):
    """Tác tử MCTS: cắm 3 chiến lược (selection, rollout, final_move) vào vòng lặp 4 bước."""

    name = "mcts"

    def __init__(self, selection, rollout, final_move,
                 iterations=None, time_limit=None, seed=None):
        """iterations: số vòng mỗi nước; time_limit: số giây mỗi nước (E5 'cùng thời gian').
        Đặt ít nhất một trong hai; đặt cả hai thì dừng khi chạm giới hạn nào trước."""
        if iterations is None and time_limit is None:
            raise ValueError("Cần đặt iterations hoặc time_limit")
        self.selection = selection
        self.rollout = rollout
        self.final_move = final_move
        self.iterations = iterations
        self.time_limit = time_limit
        self.rng = random.Random(seed)      # RNG riêng (quy ước 7): chạy lại cùng seed ra cùng kết quả
        self._stats = {}                    # để last_stats() gọi trước select_move không lỗi

    def select_move(self, state: MNKState) -> int:
        """Chạy MCTS từ thế cờ `state`, trả về nước đi. Không sửa `state` (mọi vòng dùng bản sao)."""
        t0 = time.perf_counter()
        root = Node(move=None, parent=None,
                    untried_moves=self._moves_for(state),
                    player_just_moved=-state.to_move)   # -to_move = người VỪA đi để tạo ra thế cờ này

        it = 0                                          # số vòng đã chạy
        while not self._should_stop(it, t0):
            self._one_iteration(root, state)
            it += 1

        move = self.final_move.pick(root, self.rng)

        self._stats = {
            "nodes": it,                                # MCTS: "nút" = số vòng lặp (cột nodes_a trong CSV)
            "time": time.perf_counter() - t0,
            "root": [(ch.move, ch.N, ch.W) for ch in root.children],   # bảng W, N ở gốc cho E0
        }
        return move

    def _moves_for(self, state: MNKState) -> list:
        """Các nước được đưa vào cây tại một nút (danh sách untried_moves ban đầu).
        Mặc định: mọi nước hợp lệ. Lớp con (TacticalMCTSAgent, tactical.py) ghi đè để cắt tỉa."""
        return state.legal_moves()

    def _should_stop(self, it: int, t0: float) -> bool:
        """True khi đã đủ số vòng HOẶC hết thời gian (giới hạn nào là None thì bỏ qua)."""
        if self.iterations is not None and it >= self.iterations:
            return True
        if self.time_limit is not None and time.perf_counter() - t0 >= self.time_limit:
            return True
        return False

    def _one_iteration(self, root: Node, root_state: MNKState) -> None:
        """MỘT vòng MCTS = một ván ảo: 4 bước, cây thêm đúng 1 nút."""
        node = root
        state = root_state.copy()           # (0) mọi nước thử chỉ đánh lên BẢN SAO

        # (1) SELECTION: nút đã mở hết (không còn nước chưa thử) VÀ có con -> đi xuống con tốt nhất.
        #     Dừng khi gặp nút còn nước chưa thử, hoặc nút kết thúc ván (không con, không nước).
        while not node.untried_moves and node.children:
            node = self._best_child(node)
            state.play(node.move)

        # (2) EXPANSION: nếu còn nước chưa thử -> lấy NGẪU NHIÊN 1 nước, tạo 1 nút con.
        if node.untried_moves:
            idx = self.rng.randrange(len(node.untried_moves))
            move = node.untried_moves.pop(idx)          # lấy ra khỏi danh sách: lần sau không thử lại
            mover = state.to_move                       # ghi TRƯỚC khi play (play đổi lượt ngay)
            state.play(move)
            child = Node(move=move, parent=node,
                         untried_moves=self._moves_for(state),   # nước được xét SAU khi đánh
                         player_just_moved=mover)
            node.children.append(child)
            node = child

        # (3) SIMULATION: chơi tiếp đến hết ván trên bản sao.
        #     Nếu node đã là thế kết thúc, rollout không đánh nước nào, trả về luôn winner().
        winner = self.rollout.run(state, self.rng)

        # (4) BACKPROP: từ nút vừa tới đi ngược lên gốc; mỗi nút tính điểm theo góc nhìn của nó.
        while node is not None:
            if winner == node.player_just_moved:
                r = 1.0                                 # người vừa đi vào nút này thắng
            elif winner == 0:
                r = 0.5                                 # hòa
            else:
                r = 0.0                                 # thua
            node.N += 1
            node.W += r
            node.W2 += r * r
            node = node.parent

    def _best_child(self, node: Node) -> Node:
        """Con có điểm selection cao nhất; nhiều con bằng điểm thì chọn ngẫu nhiên có seed.
        Cùng khuôn với MaxN.pick (tìm max -> gom các phần tử bằng max -> rng.choice),
        khác ở thứ được so sánh (điểm UCT thay vì N) và thời điểm dùng (mọi tầng, mọi vòng)."""
        scores = [self.selection.score(node, ch) for ch in node.children]   # tính điểm MỘT lần
        max_point = max(scores)
        best_children = [ch for ch, s in zip(node.children, scores) if s == max_point]
        return self.rng.choice(best_children)

    def reset(self, seed: int) -> None:
        """Đặt lại RNG trước mỗi ván (arena.play_match gọi hàm này)."""
        self.rng = random.Random(seed)

        
    def last_stats(self) -> dict:
        """Số liệu của lần select_move gần nhất: nodes (= số vòng), time, bảng gốc (move, N, W)."""
        return self._stats