import csv

from tttai.agents.alphabeta import AlphaBetaAgent
from tttai.agents.minimax import MinimaxAgent
from tttai.agents.evaluation import evaluate
from tttai.arena import play_game, play_match


def test_hai_ab_hoan_hao_luon_hoa_3x3(tmp_path):
    '''Hai tác tử hoàn hảo trên 3×3 thì mọi ván đều hòa (giá trị trò chơi là hòa). 
    Đồng thời kiểm tra arena đổi lượt đúng: ván chẵn A cầm X, ván lẻ B cầm X.'''
    out = tmp_path / "ab.csv"
    a = AlphaBetaAgent(ordering="heuristic")
    b = AlphaBetaAgent(ordering="heuristic")
    play_match(a, b, 6, 3, 3, 3, seed0=0, out_csv=out, exp_id="t")
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert all(r["result_a"] == "draw" for r in rows)
    assert [r["a_is_x"] for r in rows] == ["True", "False"] * 3


def test_minimax_choi_duoc_qua_arena():
    '''MinimaxAgent đấu được qua arena, và last_stats truyền đúng số nút sang arena.'''
    r = play_game(MinimaxAgent(), AlphaBetaAgent(ordering="heuristic"), 3, 3, 3)
    assert r["winner"] == 0
    assert r["nodes_x"] > 0 and r["nodes_o"] > 0


def test_reset_tai_lap_duoc():
    '''Cùng seed thì hai ván ra đúng cùng một chuỗi nước. 
    Đây là điều kiện để thực nghiệm tái lập được.'''
    a = AlphaBetaAgent(depth=2, evaluate=evaluate, ordering="eval", radius=1)
    ket_qua = []
    for _ in range(2):
        a.reset(123)
        ket_qua.append(play_game(a, a, 9, 9, 5, opening=[40, 41])["moves"])
    assert ket_qua[0] == ket_qua[1]