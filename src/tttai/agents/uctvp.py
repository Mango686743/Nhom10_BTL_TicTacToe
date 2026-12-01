"""uctvp.py – K33: UCT-VP, cải tiến đề xuất (bonus B3) [LT 7.3].

    VP_i = Q_i + c · ρ_i · sqrt(ln N_parent / N_i) + λ · H_i / (N_i + 1)

  σ̂²_i = W2_i/N_i − Q_i²                        phương sai mẫu của điểm (W2 = tổng bình phương điểm, đã có trong Node)
  V_i  = σ̂²_i + sqrt(2 ln N_parent / N_i)       cận trên của phương sai (như UCB1-Tuned)
  ρ_i  = min{1, sqrt(4 V_i)} ∈ (0, 1]           hệ số co theo phương sai: nhánh ổn định (vd chắc chắn hòa) bớt được khám phá
  H_i  = 1 / (1 + e^(−Δ_i/τ)) ∈ (0, 1)          tiên nghiệm, Δ_i = move_delta của A (theo góc nhìn người đi nước i)

Bốn cấu hình ablation [LT 7.3.4] = bật/tắt độc lập hai thành phần:
  UCT    : use_variance=False, lam=0   -> ĐÚNG UCT gốc (test kiểm tra từng chữ số)
  UCT+V  : use_variance=True,  lam=0
  UCT+P  : use_variance=False, lam>0
  UCT-VP : use_variance=True,  lam>0

Cách lấy bàn cờ để tính Δ_i mà KHÔNG phải sửa mcts.py: MCTSAgentVP ghi lại thế cờ gốc khi bắt đầu select_move;
lần đầu cần H_i của một nút, UCTVP dựng lại bàn cờ ngay trước nước i bằng cách đánh lại các nước trên đường
gốc -> nút cha, rồi lưu H_i vào nút (mỗi nút chỉ tính MỘT lần) [LT 7.3.3, ý 3: chi phí thấp].
"""
import math

from tttai.agents.evaluation import move_delta
from tttai.agents.mcts import MCTSAgent
from tttai.agents.selection import SelectionPolicy


class UCTVP(SelectionPolicy):
    def __init__(self, c=math.sqrt(2), use_variance=True, lam=1.0, tau=1.0):
        self.c = c
        self.use_variance = use_variance
        self.lam = lam
        self.tau = tau
        self.root_state = None          # MCTSAgentVP gán ở đầu mỗi select_move

    # ---------- các thành phần (tách riêng để test và để in ra khi phân tích) ----------
    def rho(self, parent, child) -> float:
        """Hệ số co theo phương sai. Tắt thành phần V -> luôn 1 (khám phá như UCT gốc)."""
        if not self.use_variance:
            return 1.0
        q = child.W / child.N
        var = max(0.0, child.W2 / child.N - q * q)        # max(0, .) chống sai số làm tròn âm rất nhỏ
        v = var + math.sqrt(2 * math.log(parent.N) / child.N)
        return min(1.0, math.sqrt(4 * v))

    def prior(self, child) -> float:
        """H_i của nút con, tính một lần rồi lưu vào thuộc tính child._H."""
        h = getattr(child, "_H", None)
        if h is None:
            path, node = [], child.parent
            while node.parent is not None:                 # các nước từ gốc xuống nút cha
                path.append(node.move)
                node = node.parent
            s = self.root_state.copy()
            for mv in reversed(path):
                s.play(mv)
            delta = move_delta(s, child.move, child.player_just_moved)
            z = max(-60.0, min(60.0, delta / self.tau))   # chặn để e^x không tràn số
            h = 1.0 / (1.0 + math.exp(-z))
            child._H = h
        return h

    def score(self, parent, child) -> float:
        if child.N == 0:
            return math.inf                                # con chưa thăm: ưu tiên thử trước (như UCT)
        q = child.W / child.N
        s = q + self.c * self.rho(parent, child) * math.sqrt(math.log(parent.N) / child.N)
        if self.lam:
            s += self.lam * self.prior(child) / (child.N + 1)
        return s


class MCTSAgentVP(MCTSAgent):
    """MCTSAgent bình thường, chỉ thêm việc đưa thế cờ gốc cho UCTVP trước khi tìm kiếm."""
    name = "mcts-vp"

    def select_move(self, state):
        if hasattr(self.selection, "root_state"):
            self.selection.root_state = state
        return super().select_move(state)


ABLATION = {                       # tên cấu hình -> (use_variance, có tiên nghiệm hay không)
    "UCT": (False, False),
    "UCT+V": (True, False),
    "UCT+P": (False, True),
    "UCT-VP": (True, True),
}
