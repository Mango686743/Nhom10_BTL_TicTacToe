"""RandomAgent: chọn ngẫu nhiên đều một ô trống.

TODO (B tự viết):
  - __init__(self, seed=None): tạo RNG riêng random.Random(seed)  -> quy ước 7 [LT 3.3]
  - select_move(state): chọn 1 nước trong state.legal_moves() bằng RNG riêng,
    KHÔNG dùng random.choice toàn cục, KHÔNG sửa state
  - last_stats(): trả về dict cho arena (vd nodes = 0, time)
Test (khi A xong mnk.py): nước trả về luôn nằm trong legal_moves(); cùng seed -> cùng chuỗi nước.
"""
from tttai.agents.base import Agent
