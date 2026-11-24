"""rollout.py – Chiến lược cho BƯỚC 3 (Simulation / rollout) của MCTS.

Vai trò: từ thế cờ ở nút vừa mở rộng, chơi tiếp đến hết ván và báo ai thắng.
Kết quả này được bước 4 (backprop) cộng vào N, W dọc đường lên gốc.
Thay được (Strategy pattern): RandomRollout bây giờ; rollout heuristic (K24) thêm sau.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:                      # tạm thời: A chưa push MNKState -> chỉ import cho type hint
    from tttai.game.mnk import MNKState


class RolloutPolicy(ABC):
    """Lớp khung: mọi kiểu rollout đều phải có hàm run()."""

    @abstractmethod
    def run(self, state: MNKState, rng) -> int:
        """Chơi tiếp từ state đến hết ván, trả về winner (+1/-1/0).
        CHÚ Ý: hàm này SỬA state -> người gọi phải truyền bản sao
        (MCTSAgent đã copy một lần ở đầu mỗi vòng lặp)."""


class RandomRollout(RolloutPolicy):
    """Rollout ngẫu nhiên: hai bên đặt quân ngẫu nhiên đều cho đến hết ván.

    Mẹo [LT 3.4.4]: xáo trộn danh sách ô trống MỘT lần rồi đánh lần lượt
    = chọn ngẫu nhiên từng bước (cùng phân phối kết quả, phần 2a của script kiểm tra), nhưng nhanh hơn.
    """

    def run(self, state: MNKState, rng) -> int:
        moves = state.legal_moves()        # rỗng nếu state đã kết thúc -> vòng for không chạy
        rng.shuffle(moves)                 # xáo TẠI CHỖ, không trả về gì
        for move in moves:
            state.play(move)               # play() tự đổi lượt -> hai bên luân phiên
            if state.is_terminal():
                break
        return state.winner()              # đặt SAU vòng lặp: mọi đường đi đều trả về kết quả