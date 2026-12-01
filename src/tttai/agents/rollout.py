"""rollout.py – Chiến lược cho BƯỚC 3 (Simulation / rollout) của MCTS.

Vai trò: từ thế cờ ở nút vừa mở rộng, chơi tiếp đến hết ván và báo ai thắng.
Kết quả này được bước 4 (backprop) cộng vào N, W dọc đường lên gốc.
Thay được (Strategy pattern): RandomRollout (ngẫu nhiên) và HeuristicRollout (K24).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from tttai.game.mnk import MNKState

DIRECTIONS = [(1, 0), (0, 1), (1, -1), (1, 1)]   # xuống, phải, chéo xuống-trái, chéo xuống-phải


class RolloutPolicy(ABC):
    """Lớp khung: mọi kiểu rollout đều phải có hàm run()."""
    name = "rollout"

    @abstractmethod
    def run(self, state: MNKState, rng) -> int:
        """Chơi tiếp từ state đến hết ván, trả về winner (+1/-1/0).
        CHÚ Ý: hàm này SỬA state -> người gọi phải truyền bản sao
        (MCTSAgent đã copy một lần ở đầu mỗi vòng lặp)."""


class RandomRollout(RolloutPolicy):
    """Rollout ngẫu nhiên: hai bên đặt quân ngẫu nhiên đều cho đến hết ván.

    Mẹo [LT 3.4.4]: xáo trộn danh sách ô trống MỘT lần rồi đánh lần lượt
    = chọn ngẫu nhiên từng bước (cùng phân phối kết quả), nhưng nhanh hơn.
    """
    name = "random"

    def run(self, state: MNKState, rng) -> int:
        moves = state.legal_moves()        # rỗng nếu state đã kết thúc -> vòng for không chạy
        rng.shuffle(moves)                 # xáo TẠI CHỖ, không trả về gì
        for move in moves:
            state.play(move)               # play() tự đổi lượt -> hai bên luân phiên
            if state.is_terminal():
                break
        return state.winner()              # đặt SAU vòng lặp: mọi đường đi đều trả về kết quả


def completes_line(board, m, n, k, move, player) -> bool:
    """True nếu `player` đặt quân vào ô trống `move` thì có >= k quân liên tiếp đi qua ô đó.
    Chỉ đọc board, không sửa. Cùng cách đếm 4 hướng x 2 chiều như MNKState.play của A."""
    r, c = divmod(move, n)
    for dr, dc in DIRECTIONS:
        count = 1                                  # chính ô `move`
        for s in (1, -1):                          # chiều thuận và chiều ngược
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < m and 0 <= cc < n and board[rr * n + cc] == player:
                count += 1
                rr, cc = rr + s * dr, cc + s * dc
        if count >= k:
            return True
    return False


def neighbors(move, m, n, radius=1):
    """Các ô cách `move` không quá `radius` theo hàng/cột/chéo (không gồm chính nó)."""
    r, c = divmod(move, n)
    out = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if (dr or dc) and 0 <= r + dr < m and 0 <= c + dc < n:
                out.append((r + dr) * n + (c + dc))
    return out


class HeuristicRollout(RolloutPolicy):
    """Rollout heuristic [LT 6.7, KTN 8.2]: mỗi bước, người đến lượt
       (1) có nước THẮNG NGAY  -> đánh nước đó;
       (2) đối thủ có nước thắng ngay -> CHẶN ô đó;
       (3) còn lại -> ngẫu nhiên trong các ô trống thuộc LÂN CẬN bán kính `radius` của quân đã có.
    Với xác suất epsilon, bỏ qua 3 luật và chọn ngẫu nhiên một ô trống bất kỳ
    -> rollout không thành tất định, vẫn còn "khám phá" (nếu không, mọi rollout từ một nút gần như giống hệt nhau).

    Vì sao chỉ cần xét ô trong lân cận cho (1), (2): một hàng k quân (k >= 2) đi qua ô vừa đặt
    luôn có một quân cùng màu nằm KỀ ô đó trên hàng -> nước thắng/chặn luôn kề một quân đã có.
    """
    name = "heuristic"

    def __init__(self, epsilon: float = 0.1, radius: int = 1):
        self.epsilon = epsilon
        self.radius = radius

    def _frontier(self, state: MNKState) -> set:
        """Tập ô trống nằm trong lân cận của ít nhất một quân trên bàn."""
        b, m, n = state.board, state.m, state.n
        front = set()
        for i, v in enumerate(b):
            if v != 0:
                front.update(j for j in neighbors(i, m, n, self.radius) if b[j] == 0)
        return front

    @staticmethod
    def _scan_tactics(state: MNKState, cells) -> dict:
        """{+1: ô mà X đặt vào thì thắng ngay, -1: ô mà O đặt vào thì thắng ngay}, xét trong `cells`."""
        b, m, n, k = state.board, state.m, state.n, state.k
        return {p: {mv for mv in cells if b[mv] == 0 and completes_line(b, m, n, k, mv, p)} for p in (1, -1)}

    def choose(self, state: MNKState, rng, frontier: set | None = None, tactics: dict | None = None) -> int:
        """Chọn MỘT nước theo luật ở trên (không sửa state).
        frontier, tactics: run() truyền vào bản cập nhật tăng dần để khỏi tính lại từ đầu mỗi bước."""
        legal = state.legal_moves()
        if rng.random() < self.epsilon:                       # nhánh epsilon: ngẫu nhiên hoàn toàn
            return rng.choice(legal)
        if frontier is None:
            frontier = self._frontier(state)
        if tactics is None:
            tactics = self._scan_tactics(state, frontier)
        me = state.to_move
        # Duyệt set số nguyên: thứ tự cố định giữa các lần chạy (hash của int là chính nó) -> tái lập theo seed.
        if tactics[me]:
            return rng.choice(tuple(tactics[me]))             # (1) thắng ngay
        if tactics[-me]:
            return rng.choice(tuple(tactics[-me]))            # (2) chặn ngay
        if frontier:
            return rng.choice(tuple(frontier))                # (3) lân cận
        return rng.choice(legal)                              # bàn trống: chưa có lân cận

    def run(self, state: MNKState, rng) -> int:
        """Chơi đến hết ván. Lân cận và tập ô thắng ngay được CẬP NHẬT TĂNG DẦN:
        đặt quân ở `mv` chỉ có thể đổi trạng thái thắng/không thắng của các ô trống nằm trên 4 đường đi qua `mv`,
        trong phạm vi k-1 ô (ô xa hơn không cùng một hàng k ô với `mv`) -> chỉ kiểm tra lại các ô đó."""
        frontier = self._frontier(state)                      # tính 1 lần, sau đó cập nhật dần
        tactics = self._scan_tactics(state, frontier)
        m, n, k = state.m, state.n, state.k
        while not state.is_terminal():
            mv = self.choose(state, rng, frontier, tactics)
            state.play(mv)
            frontier.discard(mv)
            frontier.update(j for j in neighbors(mv, m, n, self.radius) if state.board[j] == 0)
            tactics[1].discard(mv)
            tactics[-1].discard(mv)
            r, c = divmod(mv, n)
            touched = []
            for dr, dc in DIRECTIONS:
                for s in (1, -1):
                    for d in range(1, k):
                        rr, cc = r + s * d * dr, c + s * d * dc
                        if not (0 <= rr < m and 0 <= cc < n):
                            break
                        touched.append(rr * n + cc)
            upd = self._scan_tactics(state, touched)
            for p in (1, -1):
                tactics[p].difference_update(touched)
                tactics[p] |= upd[p]
        return state.winner()
