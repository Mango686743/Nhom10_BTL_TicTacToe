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
        self.depth = depth
        self.evaluate = evaluate
        self.radius = radius
        self.rng = random.Random(seed)
        self.nodes = 0
        self.name = "Minimax" if depth is None else f"Minimax(d={depth})"
        self._stats = {}

    def moves(self, state):
        if self.radius is None:
            return state.legal_moves()
        return candidate_moves(state, self.radius)

    def minimax(self, state, depth, ply=0):
        self.nodes += 1

        if state.is_terminal():
            if self.evaluate is None:
                return state.winner()
            return state.winner() * (WIN - ply)

        if depth is not None and depth == 0:
            return self.evaluate(state)

        next_depth = None if depth is None else depth - 1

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