"""final_move.py – Quy tắc chọn NƯỚC CUỐI CÙNG sau khi MCTS chạy xong.

Vai trò: tìm kiếm xong thì nhìn các con của gốc và chọn một nước để trả cho arena.
Khác với selection.py: UCT dùng TRONG lúc tìm kiếm (chọn nhánh để thử tiếp),
còn quy tắc ở đây dùng MỘT lần ở CUỐI, chỉ tại gốc.
Thay được: MaxN bây giờ; MaxWN thêm cho thí nghiệm E4 [LT 6.6].
"""
import math
from abc import ABC, abstractmethod

from tttai.agents.mcts import Node


class FinalMoveRule(ABC):
    """Lớp khung: mọi quy tắc chọn nước cuối đều phải có hàm pick()."""

    @abstractmethod
    def pick(self, root: Node, rng) -> int:
        """Chọn nước cuối cùng từ các con của root; rng để phá hòa (quy ước 7)."""


class MaxN(FinalMoveRule):
    """max-N: chọn con của gốc được thăm nhiều nhất (N lớn nhất) [KTN 7.7].

    N lớn = UCT đã liên tục chọn nhánh đó qua rất nhiều vòng -> ổn định hơn W/N,
    vì W/N của một nhánh ít lượt thăm có thể cao do may mắn.
    """

    def pick(self, root: Node, rng) -> int:
        # Bước 1: tìm N lớn nhất trong các con
        max_n = -math.inf
        for child_node in root.children:
            if child_node.N > max_n:
                max_n = child_node.N

        # Bước 2: gom mọi con có N bằng giá trị lớn nhất (có thể nhiều con hòa nhau)
        best_children = []
        for child_node in root.children:
            if child_node.N == max_n:
                best_children.append(child_node)

        # Bước 3: phá hòa ngẫu nhiên có seed, trả về NƯỚC ĐI (int) chứ không phải Node
        return rng.choice(best_children).move


class MaxWN(FinalMoveRule):
    """max-W/N: chọn con của gốc có tỷ lệ điểm W/N cao nhất (dùng cho E4 so sánh với max-N).

    Điểm yếu (lý do max-N thường tốt hơn [KTN 7.7]): một nhánh chỉ được thăm 1–2 lần mà
    tình cờ thắng có W/N = 1.0 và được chọn, dù chưa đủ bằng chứng. Con chưa thăm (N=0) bị bỏ qua.
    """

    def pick(self, root: Node, rng) -> int:
        visited = [ch for ch in root.children if ch.N > 0]
        best = max(ch.W / ch.N for ch in visited)
        best_children = [ch for ch in visited if ch.W / ch.N == best]
        return rng.choice(best_children).move
