"""Giao diện chung cho mọi tác tử [LT 3.4.2].

Mọi tác tử (Random, Minimax, Alpha-Beta, MCTS) kế thừa Agent, nên arena.py
cho bất kỳ hai tác tử nào đấu với nhau mà không cần biết bên trong.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # chỉ dùng cho type hint, tránh import vòng khi mnk.py chưa xong
    from tttai.game.mnk import MNKState
    #VÌ MNKState bạn QA chưa đẩy lên nên khai báo để tránh báo lỗi import ko có hàm

#Sau khi có MNKState hoàn thiện thì xóa hết các dòng import trên và bỏ cmt dòng dưới
#from tttai.game.mnk import MNKState

class Agent(ABC): #Cú pháp kế thừa lớp abc để thành abstract class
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

#Đây là class abstract (hợp đồng) nên ko cần code logic bên trong hàm:)) ĐM lâu ko học xong quên cm mất, cứ cố code thử