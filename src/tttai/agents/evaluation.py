# Hàm lượng giá theo phương pháp cửa sổ và các công cụ cho bàn lớn

from tttai.game.mnk import X, O, EMPTY, DIRECTIONS

_WINDOW_CACHE = {}

def get_windows(m, n, k):
    # Trả về (danh sách cửa sổ, bản đồ ô -> các cửa sổ đi qua ô đó)
    key = (m, n, k)
    if key in _WINDOW_CACHE:
        return _WINDOW_CACHE[key]

    windows = []
    for r in range(m):
        for c in range(n):
            for dr, dc in DIRECTIONS:
                end_r = r + (k - 1) * dr
                end_c = c + (k - 1) * dc

                if 0 <= end_r < m and 0<= end_c < n:
                    cells = tuple((r + i * dr) * n + (c + i * dc) for i in range(k))
                    windows.append(cells)

    cell_windows = [[] for _ in range(m * n)]
    for w in windows:
        for cell in w:
            cell_windows[cell].append(w)

    _WINDOW_CACHE[key] = (windows, cell_windows)
    return windows, cell_windows

def weight(count):
    # Trọng số của một cửa sổ có 'count' quân cùng màu: 0, 1, 10, 100, 1000...
    if count == 0:
        return 0
    return 10 ** (count - 1)

def window_score(board, window):
    # Điểm của một cửa sổ theo góc nhìn của X
    x_count = 0
    o_count = 0
    for cell in window:
        if board[cell] == X:
            x_count += 1
        elif board[cell] == O:
            o_count += 1
    if x_count > 0 and o_count > 0:
        return 0
    if x_count > 0:
        return weight(x_count)
    return -weight(o_count)

def evaluate(state):
    # Điểm lượng giá của cả bàn cờ, theo góc nhìn của X
    windows, _ = get_windows(state.m, state.n, state.k)
    total = 0
    for w in windows:
        total += window_score(state.board, w)
    return total

def move_delta(state, move, player):
    """ Điểm lượng giá thay đổi bao nhiêu (theo góc nhìn của từng player) 
    nếu X đặt quân vào ô trống -> chỉ xét các cửa sổ đi qua ô đó"""
    _, cell_windows = get_windows(state.m, state.n, state.k)
    board = state.board
    before = 0
    for w in cell_windows[move]:
        before += window_score(board, w)
    board[move] = player
    after = 0
    for w in cell_windows[move]:
        after += window_score(board, w)
    board[move] = EMPTY
    return (after - before) * player

def candidate_moves(state, radius=1):
    # Các ô trống cách mọt quân bất kỳ không quá `radius` ô (khoảng cách Chebyshev)
    if state.num_moves == 0:
        return [(state.m // 2) * state.n + state.n // 2]
    if state.is_terminal():
        return []
    m, n = state.m, state.n
    result = []
    for i in range(m * n):
        if state.board[i] != EMPTY:
            continue
        r, c = i // n, i % n
        near = False
        for rr in range(max(0, r - radius), min(m, r + radius + 1)):
            for cc in range(max(0, c - radius), min(n, c + radius + 1)):
                if state.board[rr * n + cc] != EMPTY:
                    near = True
                    break
            if near:
                break
        if near:
            result.append(i)
    return result
