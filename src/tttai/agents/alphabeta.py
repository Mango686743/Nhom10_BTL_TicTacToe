"""Thuật toán Alpha-Beta có đếm nút và hai kiểu sắp xếp nước đi."""
import random
import time

from tttai.game.mnk import X, DIRECTIONS

INF = float("inf")
EPS = 1e-9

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

class AlphaBetaAgent:
    def __init__(self, depth = None, evaluate=None, ordering="natural", seed=0):
        self.depth = depth
        self.evaluate = evaluate
        self.ordering = ordering #thứ tự duyệt: natural: theo chỉ số 0,1,2,../ heuristic: theo ô nằm trên nhiều đường nhất
        self.rng = random.Random(seed)
        self.nodes = 0
        self.name = f"AlphaBeta({ordering})" if depth is None else f"AlphaBeta(d={depth},{ordering})"
        self._stats = {}
        self._counts = None

    def ordered_moves(self, state):
        moves = state.legal_moves()
        if self.ordering == "natural":
            return moves
        if self._counts is None:
            self._counts = line_counts(state.m, state.n, state.k)
        return sorted(moves, key=lambda mv: -self._counts[mv])

    def alphabeta(self, state, depth, alpha, beta):
        self.nodes += 1

        if state.is_terminal():
            return state.winner()

        if depth is not None and depth == 0:
            return self.evaluate(state)

        next_depth = None if depth is None else depth - 1

        if state.to_move == X:
            value = -INF
            for mv in self.ordered_moves(state):
                state.play(mv)
                value = max(value, self.alphabeta(state, next_depth, alpha, beta))
                state.undo(mv)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = INF
            for mv in self.ordered_moves(state):
                state.play(mv)
                value = min(value, self.alphabeta(state, next_depth, alpha, beta))
                state.undo(mv)
                beta = min(beta, value)
                if alpha >= beta:
                    break
        return value

    def select_move(self, state):
        start = time.perf_counter()
        self.nodes = 0
        player = state.to_move
        next_depth = None if self.depth is None else self.depth - 1

        best_score = -INF
        best_moves = []
        for mv in self.ordered_moves(state):
            state.play(mv)
            if player == X:
                v = self.alphabeta(state, next_depth, best_score - EPS, INF)
            else:
                v = self.alphabeta(state, next_depth, - INF, -best_score + EPS)
            state.undo(mv)
            score = v * player
            if score > best_score:
                best_score = score
                best_moves = [mv]
            elif score == best_score:
                best_moves.append(mv)

        move = self.rng.choice(best_moves)
        self._stats = {"nodes": self.nodes,
                       "time": time.perf_counter() - start,
                       "value": best_score}

        return move

    def last_stats(self):
        return self._stats