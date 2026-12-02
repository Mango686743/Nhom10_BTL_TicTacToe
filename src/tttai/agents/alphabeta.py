"""Thuật toán Alpha-Beta có đếm nút và hai kiểu sắp xếp nước đi."""
import random
import time

from tttai.agents.base import Agent
from tttai.game.mnk import X, DIRECTIONS
from tttai.agents.evaluation import candidate_moves, move_delta
from tttai.game.mnk import X, DIRECTIONS
from tttai.agents.evaluation import candidate_moves, move_delta

INF = float("inf")
EPS = 1e-9
WIN = 1000000

# Cơ sở của thứ tự heuristic
def line_counts(m, n, k):
    # Với mỗi ô, đếm số đoạn k ô liên tiếp (theo 4 hướng) đi qua ô đó.
    counts = [0] * (m * n)
    for r in range(m):
        for c in range(n):
            for dr, dc in DIRECTIONS:
                end_r = r + (k - 1) * dr
                end_c = c + (k - 1) * dc
                if 0 <= end_r < m and 0 <= end_c < n:
                    for i in range(k):
                        counts[(r + i * dr) * n + (c + i * dc)] += 1
    return counts

class AlphaBetaAgent(Agent):
    def __init__(self, depth = None, evaluate=None, ordering="natural", seed=0, radius=None, time_limit=None):
        self.depth = depth
        self.evaluate = evaluate
        self.ordering = ordering 
        self.rng = random.Random(seed)
        self.nodes = 0
        self.name = f"AlphaBeta({ordering})" if depth is None else f"AlphaBeta(d={depth},{ordering})"
        self._stats = {}
        self._counts = None
        self.radius = radius
        self.time_limit = time_limit
        self.deadline = None

    '''
    - natural: theo chỉ số 0,1,2,.. -> dùng đối chứng
    - heuristic: Ô nằm trên nhiều đường thắng nhất đi trước -> 3x3
    - eval: Nước làm hàm lượng giá tăng nhiều nhất đi trước -> 9x9
    '''
    def ordered_moves(self, state):
        if self.radius is None:
            moves = state.legal_moves()
        else:
            moves = candidate_moves(state, self.radius)
        if self.ordering == "natural":
            return moves
        if self.ordering == "eval":
            player = state.to_move
            return sorted(moves, key=lambda mv: -move_delta(state, mv, player))
        
        if self._counts is None:
            self._counts = line_counts(state.m, state.n, state.k)
        return sorted(moves, key=lambda mv: -self._counts[mv])

    def alphabeta(self, state, depth, alpha, beta, ply=0):
        self.nodes += 1

        if self.deadline is not None and self.nodes % 1000 == 0:
            if time.perf_counter() > self.deadline:
                raise TimeoutError

        if state.is_terminal():
            if self.evaluate is None:
                return state.winner()
            return state.winner() * (WIN - ply)

        if depth is not None and depth == 0:
            return self.evaluate(state)

        next_depth = None if depth is None else depth - 1

        if state.to_move == X:
            value = -INF
            for mv in self.ordered_moves(state):
                state.play(mv)
                value = max(value, self.alphabeta(state, next_depth, alpha, beta, ply + 1))
                state.undo(mv)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = INF
            for mv in self.ordered_moves(state):
                state.play(mv)
                value = min(value, self.alphabeta(state, next_depth, alpha, beta, ply + 1))
                state.undo(mv)
                beta = min(beta, value)
                if alpha >= beta:
                    break
        return value

    '''
    search_root giữ vai trò như select_move của Minimax: thử từng nước, chấm điểm, 
    nhớ nước tốt nhất, nhân * player để đổi góc nhìn, và chọn ngẫu nhiên khi hoà điểm.'''
    def search_root(self, state, depth, first_move=None):
        player = state.to_move
        next_depth = None if depth is None else depth - 1
        moves = self.ordered_moves(state)
        if first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)

        best_score = -INF
        best_moves = []
        for mv in moves:
            state.play(mv)
            if player == X:
                v = self.alphabeta(state, next_depth, best_score - EPS, INF, 1)
            else:
                v = self.alphabeta(state, next_depth, -INF, -best_score + EPS, 1)

            state.undo(mv)
            score = v * player
            if score > best_score:
                best_score = score
                best_moves = [mv]
            elif score == best_score:
                best_moves.append(mv)
        return self.rng.choice(best_moves), best_score

    def select_move(self, state):
        start = time.perf_counter()
        self.nodes = 0
        work = state.copy()

        if self.time_limit is None:
            self.deadline = None
            move, score = self.search_root(work, self.depth)
            reached = self.depth
        else:
            self.deadline = start + self.time_limit
            move = self.ordered_moves(work)[0]
            score = None
            reached = 0
            max_d = work.m * work.n - work.num_moves
            if self.depth is not None:
                max_d = min(max_d, self.depth)
            try:
                for d in range(1, max_d + 1):
                    move, score = self.search_root(work, d, first_move=move)
                    reached = d
            except TimeoutError:
                pass
            self.deadline = None

        self._stats = {"nodes": self.nodes,
                       "time": time.perf_counter() - start,
                       "value": score,
                       "depth": reached}
        return move

    def reset(self, seed):
        """Đặt lại bộ sinh ngẫu nhiên trước mỗi ván (arena.play_match gọi hàm này)."""
        self.rng = random.Random(seed)
        self.nodes = 0

    def last_stats(self):
        return self._stats