"""Giao diện chung cho mọi tác tử [LT 3.4.2].

Mọi tác tử (Random, Minimax, Alpha-Beta, MCTS) kế thừa Agent, nên arena.py
cho bất kỳ hai tác tử nào đấu với nhau mà không cần biết bên trong.
"""
import random
from abc import ABC, abstractmethod
from tttai.game.mnk import MNKState

class Agent(ABC):
    name: str = "agent"

    @abstractmethod
    def select_move(self, state: MNKState) -> int:
        """Trả về chỉ số ô i = r*n + c của nước đi [LT 3.3, quy ước 1-2].

        Khi hàm trả về, `state` phải y như lúc nhận vào (dùng copy() hoặc play/undo).
        """
    def last_stats(self) -> dict:
        """Thống kê của lần select_move gần nhất, vd {"nodes": ..., "time": ...,
        "root": [(move, N, W), ...]}. arena.py đọc để ghi CSV."""
        return {}

    def reset(self, seed) -> None:
        """Đặt lại RNG riêng theo seed của ván mới (arena gọi ở đầu mỗi ván).
        Nhờ vậy mỗi ván chỉ phụ thuộc seed của chính nó -> xem lại riêng một ván được.
        Mọi agent đều dùng self.rng (quy ước 7) nên hàm này dùng chung cho tất cả."""
        self.rng = random.Random(seed)

#Đây là class abstract (hợp đồng) nên ko cần code logic bên trong hàm:)) ĐM lâu ko học xong quên cm mất, cứ cố code thử