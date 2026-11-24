"""test_mcts.py – Kiểm thử MCTSAgent (K08) [LT Ch.4, dòng test_mcts].

Mục đích: chứng minh MCTS cài đúng TRƯỚC khi dùng nó để chạy thí nghiệm lấy số liệu.
Mỗi test = một tính chất mà MCTS đúng bắt buộc phải có; sai một test là có lỗi trong code.

Chạy: 

pytest tests/test_mcts.py -v        # -v: in tên từng test kèm PASSED/FAILED
pytest -k block -v                  # chỉ chạy những test có chữ "block" trong tên

"""
import math
import warnings
from collections import Counter

import pytest

# ===== Import MNKState =====
try:
    from tttai.game.mnk import MNKState
except ImportError:
    # TẠM THỜI: A chưa push mnk.py -> dùng stub ở gốc repo. XOÁ KHỐI except NÀY KHI A PUSH.
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from scratch_mnk_stub import MNKState
    warnings.warn("test_mcts đang chạy với STUB MNKState, chưa phải code thật của A")

from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT


# ===== Hàm phụ trợ =====
def make_state(moves):
    """Dựng thế cờ 3x3 bằng cách đánh lần lượt `moves` từ bàn trống (X đi trước)."""
    s = MNKState(3, 3, 3)
    for mv in moves:
        s.play(mv)
    return s


def make_agent(iterations, seed, c=math.sqrt(2)):
    """MCTS cấu hình chuẩn của test: UCT gốc, rollout ngẫu nhiên, max-N."""
    return MCTSAgent(selection=UCT(c), rollout=RandomRollout(), final_move=MaxN(),
                     iterations=iterations, seed=seed)


def root_table(agent):
    """Bảng gốc của lần select_move gần nhất dạng {move: (N, W)}."""
    return {m: (N, W) for m, N, W in agent.last_stats()["root"]}


# ===== Các thế cờ dùng trong test (bàn 3x3, ô đánh số 0..8 theo hàng) =====
# Thế cờ của đề:   O X .  /  . O .  /  X . .   X đi. O dọa chéo 0-4-8 -> nước đúng duy nhất: 8
DE = [1, 0, 6, 4]                 # X1, O0, X6, O4
# Thắng ngay:      X X .  /  O O .  /  . . .   X đi. X thắng ở 2; O cũng đang dọa ở 5
#                  -> kiểm tra "thắng ngay" được ưu tiên hơn "chặn"
WIN_NOW = [0, 3, 1, 4]            # X0, O3, X1, O4
# Chặn ngay:       O X .  /  O . X  /  . . .   X đi. X không có nước thắng; O dọa cột 0-3-6 -> phải chặn 6
BLOCK_NOW = [1, 0, 5, 3]          # X1, O0, X5, O3

# Số iteration / số seed cho các test "chọn đúng nước": 100 iteration, 200 seed [LT Ch.4].
# Đo trước trên 200 seed: ở 50 iteration thế BLOCK_NOW còn sai 1/200; 100 iteration là mức đầu tiên
# cả ba thế cờ đều đúng 200/200.
ITERS, SEEDS = 100, range(200)


# ===== TEST 1: tổng N các con của gốc = N gốc = số iteration =====
@pytest.mark.parametrize("moves", [[], DE, WIN_NOW, BLOCK_NOW], ids=["empty", "de", "win", "block"])
@pytest.mark.parametrize("iterations", [1, 37, 500])
def test_sum_child_visits_equals_iterations(moves, iterations):
    """Mỗi vòng lặp đi qua gốc đúng 1 lần và xuống đúng 1 con -> Σ N_con = N_gốc = số vòng.
    Sai khi: backprop bỏ sót/cộng thừa, hoặc vòng lặp chạy sai số lần."""
    agent = make_agent(iterations, seed=0)
    agent.select_move(make_state(moves))
    stats = agent.last_stats()
    assert stats["nodes"] == iterations
    assert sum(N for _, N, _ in stats["root"]) == iterations


# ===== TEST 2: thế cờ của đề -> 100% chọn ô 8 =====
def test_de_position_always_blocks_at_8():
    """[LT Ch.4] 200 seed x 100 iteration, c=√2 -> 100% chọn ô 8.
    Bắt được: quên state.copy(). Lưu ý (đã thử cài lỗi): riêng test này KHÔNG bắt được lỗi góc nhìn
    ở tầng của O, vì ở 100 iteration cây còn nông, quyết định ở gốc vẫn đúng -> cần test 4, 5."""
    s = make_state(DE)
    picks = Counter(make_agent(ITERS, sd).select_move(s) for sd in SEEDS)
    assert picks == {8: len(SEEDS)}, f"Phân bố nước chọn: {dict(picks)}"


# ===== TEST 3: có nước thắng ngay -> lấy nước đó =====
def test_takes_immediate_win():
    """X thắng được ở 2 (dù O cũng dọa ở 5) -> phải chọn 2.
    Kiểm tra MCTS nhận ra nước kết thúc ván ngay (nút kết thúc: selection dừng, rollout trả winner luôn)."""
    s = make_state(WIN_NOW)
    picks = Counter(make_agent(ITERS, sd).select_move(s) for sd in SEEDS)
    assert picks == {2: len(SEEDS)}, f"Phân bố nước chọn: {dict(picks)}"


# ===== TEST 4: đối thủ dọa thắng ngay -> chặn =====
def test_blocks_immediate_threat():
    """X không thắng được ngay, O dọa cột 0-3-6 -> phải chặn 6.
    Bắt được (đã thử cài lỗi): GÓC NHÌN sai – tầng của O chọn nước tốt cho X nên O không bị coi là nguy hiểm."""
    s = make_state(BLOCK_NOW)
    picks = Counter(make_agent(ITERS, sd).select_move(s) for sd in SEEDS)
    assert picks == {6: len(SEEDS)}, f"Phân bố nước chọn: {dict(picks)}"


# ===== TEST 5: W/N của ô 8 ≈ 0.52 ở 10 000 iteration =====
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_wn_of_8_at_10000_iterations(seed):
    """[LT Ch.4] W/N(8) ≈ 0.52: sau khi chặn, chơi tốt thì hòa (0.5); W/N tiến dần về giá trị đó.
    Ngưỡng [0.51, 0.53]: đo trên 20 seed W/N nằm trong 0.5174–0.5177, nên ±0.01 vẫn rất rộng
    nhưng vẫn bắt được (đã thử cài lỗi): góc nhìn sai, và hòa tính 0 thay vì 0.5."""
    agent = make_agent(10_000, seed)
    agent.select_move(make_state(DE))
    N, W = root_table(agent)[8]
    assert 0.51 <= W / N <= 0.53, f"W/N(8) = {W / N:.4f}"


# ===== TEST 6: select_move không sửa state (hợp đồng trong base.py) =====
@pytest.mark.parametrize("moves", [[], DE, WIN_NOW, BLOCK_NOW], ids=["empty", "de", "win", "block"])
def test_select_move_does_not_modify_state(moves):
    """Arena dùng chính đối tượng state cho ván thật; MCTS chỉ được đánh lên bản sao.
    Sai khi: quên state.copy() trong _one_iteration."""
    s = make_state(moves)
    before = (list(s.board), s.to_move, s.winner())
    make_agent(200, seed=0).select_move(s)
    assert (list(s.board), s.to_move, s.winner()) == before


# ===== TEST 7: cùng seed -> cùng kết quả; khác seed -> khác bảng gốc (quy ước 7) =====
def test_same_seed_reproducible():
    """Chạy lại thí nghiệm phải ra đúng số cũ. Sai khi: dùng random toàn cục thay vì self.rng."""
    s = make_state(DE)
    a1, a2, a3 = make_agent(500, 7), make_agent(500, 7), make_agent(500, 8)
    m1, m2 = a1.select_move(s), a2.select_move(s)
    a3.select_move(s)
    assert m1 == m2 and a1.last_stats()["root"] == a2.last_stats()["root"]
    assert a1.last_stats()["root"] != a3.last_stats()["root"]


# ===== TEST 8: chế độ giới hạn thời gian (E5 "cùng thời gian") =====
def test_time_limit_mode():
    """Chỉ đặt time_limit (không đặt iterations) vẫn chạy được, trả về nước hợp lệ."""
    s = make_state(DE)
    agent = MCTSAgent(selection=UCT(), rollout=RandomRollout(), final_move=MaxN(),
                      time_limit=0.05, seed=0)
    move = agent.select_move(s)
    stats = agent.last_stats()
    assert move in s.legal_moves()
    assert stats["nodes"] > 0
    assert stats["time"] < 0.05 + 0.05          # cho phép vượt tối đa 1 vòng lặp + chi phí chọn nước