"""tactical.py – Cải tiến cho demo: MCTS kiểm tra chiến thuật NGAY TRONG CÂY.

Vấn đề (đo trên bộ 20 thế cờ chiến thuật 9x9 của K36, 3 seed, 2000 iteration):
  MCTS rollout ngẫu nhiên chỉ chặn đúng 7/21 lần "đối thủ sắp thắng"; rollout heuristic còn tệ hơn (1/21)
  vì trong rollout hai bên đều biết chặn nên mọi nước ở gốc trông an toàn như nhau.
Cách sửa: khi tạo một nút (danh sách nước sẽ thử ở nút đó):
  (1) nếu người đến lượt có nước THẮNG NGAY -> chỉ giữ các nước thắng;
  (2) ngược lại, nếu đối thủ có nước thắng ngay -> chỉ giữ các ô CHẶN (ô đối thủ đặt vào sẽ thắng);
  (3) còn lại -> mọi nước hợp lệ (như MCTS thường).
Vì sao cắt như vậy KHÔNG làm mất nước tốt: ở (1) đánh nước thắng là tối ưu; ở (2) mọi nước không chặn
đều để đối thủ thắng ngay ở lượt sau (nếu đối thủ dọa 2 ô thì đằng nào cũng thua, giữ cả 2 ô chặn).
Chi phí: chỉ tính MỘT lần khi tạo mỗi nút (không phải mỗi bước rollout), và chỉ xét ô kề một quân đã có,
vì một hàng k quân đi qua ô vừa đặt luôn có quân cùng màu nằm kề ô đó.
LƯU Ý: dùng cho DEMO (gui.py). Các thí nghiệm E0–E7 trong báo cáo chạy với MCTS gốc, không có phần này.
"""
from tttai.agents.rollout import completes_line, neighbors
from tttai.agents.uctvp import MCTSAgentVP


def tactical_moves(state):
    """Nước được xét theo luật (1)–(3) ở trên. Không sửa state."""
    legal = state.legal_moves()
    if not legal:
        return legal
    b, m, n, k = state.board, state.m, state.n, state.k
    me = state.to_move
    near = sorted({j for i, v in enumerate(b) if v != 0 for j in neighbors(i, m, n, 1) if b[j] == 0})
    wins = [mv for mv in near if completes_line(b, m, n, k, mv, me)]
    if wins:
        return wins
    blocks = [mv for mv in near if completes_line(b, m, n, k, mv, -me)]
    if blocks:
        return blocks
    return legal


class TacticalMCTSAgent(MCTSAgentVP):
    """MCTS (UCT hoặc UCT-VP tuỳ selection truyền vào) + kiểm tra thắng/chặn ngay tại mọi nút của cây."""
    name = "mcts-tactical"

    def _moves_for(self, state):
        return tactical_moves(state)
