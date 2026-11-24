""" Bộ gải hoàn hảo cho Tic-Tac-Toe 3x3, có ghi nhớ kết quả"""
from tttai.game.mnk import X

_cache = {}
def value(state):
    """Giá trị Minimax của thế cờ, theo góc nhìn của X: +1, 0 hoặc -1."""
    if state.m * state.n > 9:
        raise ValueError("solver chỉ dùng cho bàn 3x3")

    key = tuple(state.board)
    if key in _cache:
        return _cache[key]

    if state.is_terminal():
        result = state.winner()
    else:
        child_values = []
        for mv in state.legal_moves():
            state.play(mv)
            child_values.append(value(state))
            state.undo(mv)
        if state.to_move == X:
            result = max(child_values)
        else:
            result = min(child_values)

    _cache[key] = result
    return result

def optimal_moves(state):
    # Tập các nước tốt nhất cho người đang đi
    player = state.to_move
    scores = {}
    for mv in state.legal_moves():
        state.play(mv)
        scores[mv] = value(state) * player
        state.undo(mv)

    best = max(scores.values())
    return {mv for mv, sc in scores.items() if sc == best}