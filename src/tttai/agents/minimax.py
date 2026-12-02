"""Thuật toán Minimax có đếm nút."""
import random
import time

from tttai.agents.base import Agent
from tttai.agents.evaluation import candidate_moves
from tttai.game.mnk import X

INF = float("inf")
WIN = 1_000_000


class MinimaxAgent(Agent):
    def __init__(self, depth=None, evaluate=None, radius=None, seed=0):
        self.depth = depth                  # Độ sâu tối đa
        self.evaluate = evaluate            # Hàm lượng giá dùng khi dừng giữ chừng
        self.radius = radius                # Chỉ xét các ô gần quân đã có
        self.rng = random.Random(seed)      
        self.nodes = 0                      # Bộ đếm nút
        self.name = "Minimax" if depth is None else f"Minimax(d={depth})"
        self._stats = {}

    ''' Nếu không giới hạn bán kính thì lấy mọi nước hợp lệ; 
    nếu có thì chỉ lấy ô gần quân
    '''
    def moves(self, state):
        if self.radius is None:
            return state.legal_moves()
        return candidate_moves(state, self.radius)

    ''' WIN - ply chỉ dùng khi có hàm lượng giá (9×9). 
    Thắng được chấm 10^6 - ply thay vì +1, để thắng sớm được điểm cao hơn thắng muộn. 
    Ví dụ thắng ở ply 1 được 999 999, thắng ở ply 3 được 999 997. 
    Nhờ vậy thuật toán không "lề mề" đi vòng vo khi đã có nước thắng ngay.
    '''
    def minimax(self, state, depth, ply=0):
        self.nodes += 1

        # TH1: lá
        if state.is_terminal():
            if self.evaluate is None:
                return state.winner()               #   3x3: trả về +1/0/-1
            return state.winner() * (WIN - ply)     

        if depth is not None and depth == 0:
            return self.evaluate(state)

        next_depth = None if depth is None else depth - 1

        # TH2: Lượt Max 
        if state.to_move == X:
            best = -INF
            for mv in self.moves(state):
                state.play(mv)
                value = self.minimax(state, next_depth, ply + 1)
                state.undo(mv)
                best = max(best, value)
        else:
            best = INF
            for mv in self.moves(state):
                state.play(mv)
                value = self.minimax(state, next_depth, ply + 1)
                state.undo(mv)
                best = min(best, value)
        return best


    '''Thử từng nước, chấm điểm thế cờ sau nước đó bằng minimax, 
    rồi chọn nước có điểm cao nhất.
    '''
    def select_move(self, state):
        start = time.perf_counter()
        self.nodes = 0
        player = state.to_move
        next_depth = None if self.depth is None else self.depth - 1

        best_value = -INF
        best_moves = []
        for mv in self.moves(state):
            state.play(mv)
            value = self.minimax(state, next_depth, 1) * player
            state.undo(mv)
            if value > best_value:
                best_value = value
                best_moves = [mv]
            elif value == best_value:
                best_moves.append(mv)

        move = self.rng.choice(best_moves)
        self._stats = {"nodes": self.nodes,
                       "time": time.perf_counter() - start,
                       "value": best_value}
        return move

    def reset(self, seed):
        """Đặt lại bộ sinh ngẫu nhiên trước mỗi ván (arena.play_match gọi hàm này)."""
        self.rng = random.Random(seed)
        self.nodes = 0

    def last_stats(self):
        return self._stats