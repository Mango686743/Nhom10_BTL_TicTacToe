"""Thuật toán Minimax có đếm nút"""
import random
import time

from tttai.game.mnk import X
from tttai.agents.base import Agent

INF = float("inf")

class MinimaxAgent(Agent):
    def __init__(self, depth = None, evaluate = None, seed = 0):
        self.depth = depth
        self.evaluate = evaluate
        self.rng = random.Random(seed)
        self.nodes = 0
        self.name = "Minmax" if depth is None else f"Minimax(d={depth})"
        self._stats = {}

    def minimax(self, state, depth):
        self.nodes += 1

        if state.is_terminal():
            return state.winner()

        if depth is not None and depth == 0:
            return self.evaluate(state)

        next_depth = None if depth is None else depth - 1

        if state.to_move == X:
            best = -INF
            for mv in state.legal_moves():
                state.play(mv)
                value = self.minimax(state, next_depth)
                state.undo(mv)
                best = max(best, value)

        else:
            best = INF
            for mv in state.legal_moves():
                state.play(mv)
                value = self.minimax(state, next_depth)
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
        for mv in state.legal_moves():
            state.play(mv)
            value = self.minimax(state, next_depth) * player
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