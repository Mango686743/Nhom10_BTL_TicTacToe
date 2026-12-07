"""arena.py – TRỌNG TÀI: cho hai tác tử đấu với nhau và ghi kết quả [LT 3.4.5].

Tầng giữa trong kiến trúc 5 lớp [LT 3.1]:
    experiments/  -> gọi play_match để chạy hàng trăm ván, ghi CSV
    arena.py      -> (file này) luật thi đấu: ai đi trước, seed, ghi kết quả
    agents/       -> chỉ biết chọn nước (select_move)
    game/         -> chỉ biết luật trò chơi (play, winner)
Arena KHÔNG in gì ra màn hình (việc của ui/), KHÔNG biết bên trong agent (chỉ gọi select_move, last_stats).
"""
import csv
import random
from pathlib import Path

from tttai.game.mnk import MNKState


# Thứ tự cột CSV, đúng LT 3.5 – mỗi ván một dòng
COLUMNS = ["exp_id", "game_id", "seed", "m", "n", "k",
           "agent_a", "config_a", "agent_b", "config_b",
           "a_is_x", "result_a", "num_moves",
           "time_a", "time_b", "nodes_a", "nodes_b"]


def random_opening(m, n, rng) -> list[int]:
    """Khai cuộc ngẫu nhiên cân bằng [LT 6.1]: 2 ô khác nhau trong vùng 3x3 giữa bàn
    (ô đầu cho X, ô sau cho O). Dùng cho 9x9 để các ván không lặp lại y hệt nhau."""
    cr, cc = m // 2, n // 2
    center = [(cr + dr) * n + (cc + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    return rng.sample(center, 2)            # sample: 2 phần tử KHÁC nhau


def play_game(agent_x, agent_o, m, n, k, opening=None, on_move=None) -> dict:
    """Chơi MỘT ván từ bàn trống đến hết.

    agent_x đi trước (+1), agent_o đi sau (-1).
    opening: danh sách nước đánh sẵn trước khi các agent bắt đầu (hoặc None).
    on_move: hàm gọi lại sau mỗi nước của agent, dạng on_move(state, move, agent)
             -> để cli.py in bàn cờ; arena tự nó không in gì.
    Trả về {"winner", "moves", "time_x", "time_o", "nodes_x", "nodes_o"}.
    """
    state = MNKState(m, n, k)
    moves = []
    for mv in (opening or []):              # khai cuộc đánh sẵn (không tính thời gian/nút cho ai)
        state.play(mv)
        moves.append(mv)

    players = {1: agent_x, -1: agent_o}
    time_used = {1: 0.0, -1: 0.0}
    nodes_used = {1: 0, -1: 0}

    while not state.is_terminal():
        side = state.to_move                # play() tự đổi to_move -> hai bên tự luân phiên
        agent = players[side]
        move = agent.select_move(state)
        if move not in state.legal_moves():  # trọng tài: nước sai luật -> dừng ngay, không chơi tiếp
            raise ValueError(f"{agent.name} đánh nước không hợp lệ {move} "
                             f"(ô trống: {state.legal_moves()})")
        stats = agent.last_stats()
        time_used[side] += stats.get("time", 0.0)
        nodes_used[side] += stats.get("nodes", 0)
        state.play(move)
        moves.append(move)
        if on_move is not None:
            on_move(state, move, agent)

    return {"winner": state.winner(), "moves": moves,
            "time_x": time_used[1], "time_o": time_used[-1],
            "nodes_x": nodes_used[1], "nodes_o": nodes_used[-1]}


def play_match(agent_a, agent_b, games, m, n, k, seed0, out_csv,
               exp_id="", config_a="", config_b="", random_open=False) -> None:
    """Chơi `games` ván giữa A và B, mỗi ván ghi THÊM một dòng vào out_csv.

    Ván chẵn: A cầm X; ván lẻ: B cầm X (đổi người đi trước [LT 6.1]).
    Seed ván g = seed0 + g; đầu mỗi ván reset RNG của hai agent theo seed đó
    -> chạy lại cùng seed0 ra đúng các ván cũ, và xem lại riêng một ván được.
    random_open=True: ván 2j và 2j+1 dùng CÙNG khai cuộc, A/B đổi màu [LT 6.1].
    LƯU Ý: file mở chế độ ghi thêm -> script thí nghiệm tự xoá CSV cũ trước khi chạy lại.
    """
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists()

    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()

        for g in range(games):
            seed = seed0 + g
            a_is_x = (g % 2 == 0)
            agent_a.reset(2 * seed)             # hai agent hai dòng số khác nhau, kể cả khi cùng loại
            agent_b.reset(2 * seed + 1)

            opening = None
            if random_open:                     # seed dạng chuỗi -> dòng số riêng, không trùng seed của agent
                opening = random_opening(m, n, random.Random(f"opening-{seed0 + g // 2}")) 
                # Dùng g // 2, cặp ván `(g=0, g=1)` cùng có `g // 2 = 0`, cặp `(g=2, g=3)` cùng có `g // 2 = 1`... 
                # => Hai ván liên tiếp dùng chính xác cùng một thế khai cuộc, chỉ đảo bên nào cầm X, bên nào cầm O. 
                # => Triệt tiêu hoàn toàn phương sai do "may mắn gặp khai cuộc có lợi" (kỹ thuật *paired testing* / *common random numbers*).

        
            x, o = (agent_a, agent_b) if a_is_x else (agent_b, agent_a)
            r = play_game(x, o, m, n, k, opening)

            # Quy đổi từ góc X/O về góc A/B
            a_side = 1 if a_is_x else -1
            if r["winner"] == 0:
                result_a = "draw"
            elif r["winner"] == a_side:
                result_a = "win"
            else:
                result_a = "loss"
            time_a, time_b = (r["time_x"], r["time_o"]) if a_is_x else (r["time_o"], r["time_x"])
            nodes_a, nodes_b = (r["nodes_x"], r["nodes_o"]) if a_is_x else (r["nodes_o"], r["nodes_x"])

            writer.writerow({
                "exp_id": exp_id, "game_id": g, "seed": seed, "m": m, "n": n, "k": k,
                "agent_a": agent_a.name, "config_a": config_a,
                "agent_b": agent_b.name, "config_b": config_b,
                "a_is_x": a_is_x, "result_a": result_a, "num_moves": len(r["moves"]),
                "time_a": round(time_a, 6), "time_b": round(time_b, 6),
                "nodes_a": nodes_a, "nodes_b": nodes_b,
            })