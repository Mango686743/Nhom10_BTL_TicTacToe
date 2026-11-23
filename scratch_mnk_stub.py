"""STUB TẠM của MNKState – CHỈ để B thử MCTS khi A chưa push mnk.py.
KHÔNG commit, KHÔNG dùng cho số liệu. Khi A push, xoá file này.
Theo đúng giao diện LT 3.4.1: board 1 chiều, to_move ±1, legal_moves() rỗng khi kết thúc,
play() kiểm tra thắng cục bộ quanh ô vừa đặt (4 hướng x 2 chiều, như cách A mô tả)."""


class MNKState:
    DIRECTIONS = [(1, 0), (0, 1), (1, -1), (1, 1)]   # xuống, phải, chéo xuống-trái, chéo xuống-phải

    def __init__(self, m=3, n=3, k=3):
        self.m, self.n, self.k = m, n, k
        self.board = [0] * (m * n)
        self.to_move = 1
        self.last_move = None
        self.num_moves = 0
        self._winner = None

    def legal_moves(self):
        if self._winner is not None:
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def play(self, move):
        p = self.to_move
        self.board[move] = p
        self.num_moves += 1
        self.last_move = move
        r, c = divmod(move, self.n)
        for dr, dc in self.DIRECTIONS:
            count = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while 0 <= rr < self.m and 0 <= cc < self.n and self.board[rr * self.n + cc] == p:
                    count += 1
                    rr, cc = rr + s * dr, cc + s * dc
            if count >= self.k:
                self._winner = p
                break
        else:
            if self.num_moves == self.m * self.n:
                self._winner = 0
        self.to_move = -p

    def winner(self):
        return self._winner

    def is_terminal(self):
        return self._winner is not None

    def copy(self):
        s = MNKState(self.m, self.n, self.k)
        s.board = list(self.board)
        s.to_move, s.last_move, s.num_moves, s._winner = self.to_move, self.last_move, self.num_moves, self._winner
        return s