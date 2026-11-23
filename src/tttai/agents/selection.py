"""selection.py – Chiến lược cho BƯỚC 1 (Selection) của MCTS.

Vai trò: chấm điểm một nút con để nút cha quyết định đi xuống nhánh nào.
MCTSAgent gọi score(cha, con) cho mọi con rồi đi xuống con có điểm cao nhất.
Đây là "đầu khoan" thay được (Strategy pattern [LT 3.1]):
UCT gốc (V1) bây giờ; V2–V4 (A) và UCT-VP (B) thêm vào file này sau.
"""
import math
from abc import ABC, abstractmethod

from tttai.agents.mcts import Node   # selection -> mcts được; mcts KHÔNG import file này (tránh import vòng)


class SelectionPolicy(ABC):
    """Lớp khung: mọi công thức chọn nút đều phải có hàm score()."""

    @abstractmethod
    def score(self, parent: Node, child: Node) -> float:
        """Điểm để nút cha chọn con; cha đi xuống con có điểm cao nhất."""


class UCT(SelectionPolicy):
    """V1 – UCT gốc: Q + c * sqrt(ln N_parent / N_i).

    Q (khai thác) = W/N: tỷ lệ điểm của nhánh, theo góc nhìn người vừa đi vào nút con
                         = người đang chọn ở nút cha -> chọn nhánh tốt cho mình.
    Số hạng sau (khám phá): lớn khi nhánh ít được thử (N_i nhỏ) mà cha đã được thăm nhiều.
    """

    def __init__(self, c: float = math.sqrt(2)):
        self.c = c   # hằng số cân bằng khai thác / khám phá (lý thuyết √2, thực tế tinh chỉnh ở E3)

    def score(self, parent: Node, child: Node) -> float:
        if child.N == 0:                 # con chưa thăm: ưu tiên thử trước (test_selection kiểm tra)
            return math.inf
        q = child.W / child.N
        explore = self.c * math.sqrt(math.log(parent.N) / child.N)   # math.log 1 tham số = ln
        return q + explore