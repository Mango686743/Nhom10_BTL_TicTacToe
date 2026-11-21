"""RandomAgent: chọn ngẫu nhiên đều một ô trống.
name='random'
Dùng để: 
- Làm đối thủ so sánh (E2a)
- Kiểm tra arena (K12)
- Sinh thế cờ ngẫu nhiên (E1)

Test (khi A xong mnk.py): nước trả về luôn nằm trong legal_moves(); cùng seed -> cùng chuỗi nước.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:  # chỉ dùng cho type hint, tránh import vòng khi mnk.py chưa xong
    from tttai.game.mnk import MNKState

from tttai.agents.base import Agent
import random
import time

class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self._last_time = 0.0

    def select_move(self, state: MNKState) -> int:
        t0 = time.perf_counter()
        legal_move_ls = state.legal_moves() #Nếu legal_move rỗng thì rng.choice sẽ báo lỗi (Đúng logic để kết thúc ván đấu)
        ran_move = self.rng.choice(legal_move_ls)
        self._last_time = time.perf_counter() - t0

        return ran_move

    def last_stats(self) -> dict:
    
        return {"nodes":0, "time":self._last_time}