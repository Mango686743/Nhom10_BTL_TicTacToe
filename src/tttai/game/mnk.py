""" Trạng thái của trò chơi (m, n, k): bàn m hàng x n cột, k quân thẳng thì thắng"""

# Các hằng số biểu diễn các trạng thái của ô
EMPTY = 0
X = 1
O = -1

'''4 hướng cần kiểm tra trạng thái thắng của 1 ô
- Mỗi tuple là một hướng (dr, dc), nghĩa là mỗi bước đi thêm dr hàng và dc cột:
- (0,1): hàng không thay đổi, cột thêm 1: ngang
- (1, 0): dọc
- (1, 1): chéo xuống phải
- (1, -1): chéo xuống trái

'''

DIRECTIONS = [(0,1), (1, 0), (1, 1), (1, -1)]

# Lớp MNKo0
class MNKState:
    def __init__(self, m=3, n=3, k=3):
        self.m = m # số hàng
        self.n = n # số cột
        self.k = k # số quân cần thẳng
        self.board = [EMPTY] * (m * n) # Tạo danh sách dài m*n, mỗi phần tử là một ô: 0 trống, 1 là X, -1 là O
        self.to_move = X # đến lượt người chơi (X or O)
        self.last_move = None # ô vừa đi
        self.num_moves = 0 # số quân đã đặt
        self._result = None
        self._history = []

    # Chỉ số khi đưa ma trận thành 1 danh sách có 9 phần tử [0,1,2,3,...]
    def index(self, r, c):
        return r * self.n + c

    def row_col(self, i):
        return i // self.n, i % self.n

    # Các nước hợp lê: các ô trống
    def legal_moves(self):
        if self._result is not None:
            return []
        ket_qua = []
        for i in range (self.m * self.n):
            if self.board[i] == EMPTY:
                ket_qua.append(i)
        return ket_qua

    def _in_board(self, r, c):
        return 0 <= r < self.m and 0 <= c < self.n

    # Người chơi p vừa đặt quân vào ô (hàng r, cột c). Nước đó có tạo ra k quân liên tiếp không?
    def _is_win_at(self, r, c, p):
        for dr, dc in DIRECTIONS:
            count = 1
            for s in (1, -1):           # đi về phía trước (s=1), rồi phía sau (s=-1)
                rr = r + s * dr
                cc = c + s * dc
                while self._in_board(rr, cc) and self.board[self.index(rr, cc)] == p:
                    count += 1          # đếm thêm một quân liền kề
                    rr += s * dr
                    cc += s * dc
            if count >= self.k:
                return True
        return False

    # Trạng thái sau khi đi nước a
    def play(self, move):
        if self._result is not None:
            raise ValueError("Ván đã kết thúc, không thể đi tiếp")
        if not (0 <= move < self.m * self. n):
            raise ValueError(f"Nước đi {move} nằm ngoài bàn cờ")
        if self.board[move] != EMPTY:
            raise ValueError(f"Ô {move} đã có quân")

        p = self.to_move
        self.board[move] = p
        self.num_moves += 1
        self.last_move = move
        self._history.append(move)

        r, c = self.row_col(move)
        if self._is_win_at(r, c, p):
            self._result = p
        elif self.num_moves == self.m * self.n:
            self._result = 0


        self.to_move = -p

    # Hoan tac
    def undo(self, move):
        if not self._history or self._history[-1] != move:
            raise ValueError(f"{move} khong phai nuoc vua di")
        self._history.pop()
        self.board[move] = EMPTY
        self.num_moves -= 1
        self.to_move = -self.to_move
        self._result = None
        self.last_move = self._history[-1] if self._history else None

    # Điểm cuối ván theo góc nhìn X: +1/0/-1
    def winner(self):
        return self._result

    # Ván đã kết thúc chưa?
    def is_terminal(self):
        return self._result is not None

    def copy(self):
        new = MNKState(self.m, self.n, self.k)
        new.board = self.board[:]
        new.to_move = self.to_move
        new.last_move = self.last_move
        new.num_moves = self.num_moves
        new._result = self._result
        new._history = self._history[:]
        return new

    def __str__(self):
        symbols = {X: "X", O: "O", EMPTY: "."}
        lines = []
        for r in range(self.m):
            row = [symbols[self.board[self.index(r, c)]] for c in range(self.n)]
            lines.append(" ".join(row))
        return "\n".join(lines)

