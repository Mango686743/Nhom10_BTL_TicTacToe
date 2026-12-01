"""K36: xây bộ thế cờ chiến thuật 9x9 (k=5) cho E7 [LT B3, E7 ý 4].

Mỗi thế cờ có ĐÚNG MỘT nước đúng, thuộc một trong ba loại:
  win1  : người đi thắng ngay được, và chỉ có một ô thắng ngay.
  block1: người đi không thắng ngay được, đối thủ dọa thắng ở đúng một ô -> phải chặn ô đó.
  win3  : không ai thắng ngay được; có đúng một nước tạo ra >= 2 ô thắng (đối thủ chỉ chặn
          được một) -> thắng chắc sau 3 nửa nước.
Nguồn thế cờ: các ván MCTS đấu MCTS trên 9x9 (khai cuộc ngẫu nhiên cân bằng).
Xác nhận: Alpha-Beta độ sâu 4 chấm điểm TỪNG nước ở gốc; nước điểm cao nhất phải duy nhất
và trùng đáp án.

Chạy:  python experiments/make_tactics.py
Ghi:   positions/tactics_9x9.json
"""
import json
import random
from pathlib import Path

from common import parse_args

from tttai.agents.alphabeta import AlphaBetaAgent, INF
from tttai.agents.evaluation import evaluate
from tttai.agents.final_move import MaxN
from tttai.agents.mcts import MCTSAgent
from tttai.agents.rollout import RandomRollout
from tttai.agents.selection import UCT
from tttai.arena import play_game, random_opening
from tttai.game.mnk import MNKState

M, N, K = 9, 9, 5
CAN_CO = {"win1": 7, "block1": 7, "win3": 6}     # số thế cờ cần cho mỗi loại (tổng 20)
DO_SAU_AB = 4


def them_tham_so(p):
    p.add_argument("--file", default="positions/tactics_9x9.json")
    p.add_argument("--max-games", type=int, default=200)


def o_thang(s, p):
    """Các ô trống mà nếu người p đặt quân vào thì p thắng ngay."""
    ket_qua = []
    for i in s.legal_moves():
        r, c = s.row_col(i)
        if s._is_win_at(r, c, p):
            ket_qua.append(i)
    return ket_qua


def phan_loai(s):
    """Trả về (loại, đáp án) nếu s là thế cờ chiến thuật có đúng một nước đúng, ngược lại None."""
    p = s.to_move
    thang_ngay = o_thang(s, p)
    doa = o_thang(s, -p)
    if len(thang_ngay) == 1:
        return "win1", thang_ngay[0]
    if thang_ngay:
        return None                          # nhiều ô thắng ngay: không duy nhất
    if len(doa) == 1:
        return "block1", doa[0]
    if doa:
        return None                          # đối thủ dọa >= 2 ô: thua chắc, không có nước đúng
    nuoc_dung = []
    for mv in s.legal_moves():
        s.play(mv)
        if len(o_thang(s, p)) >= 2 and not o_thang(s, -p):
            nuoc_dung.append(mv)
        s.undo(mv)
    if len(nuoc_dung) == 1:
        return "win3", nuoc_dung[0]
    return None


def xac_nhan_ab(s, dap_an):
    """Alpha-Beta độ sâu 4 chấm từng nước ở gốc (góc nhìn người đi).
    Trả về điểm của đáp án nếu đáp án là nước điểm cao nhất DUY NHẤT, ngược lại None."""
    ab = AlphaBetaAgent(depth=DO_SAU_AB, evaluate=evaluate, ordering="eval", radius=2)
    p = s.to_move
    diem = {}
    for mv in ab.ordered_moves(s):
        s.play(mv)
        diem[mv] = ab.alphabeta(s, DO_SAU_AB - 1, -INF, INF, 1) * p
        s.undo(mv)
    cao_nhat = max(diem.values())
    tot_nhat = [mv for mv, v in diem.items() if v == cao_nhat]
    if tot_nhat == [dap_an]:
        return cao_nhat
    return None


def mot_van(seed):
    """Chơi một ván MCTS (c=0.5) đấu MCTS chuẩn (c=1.4), cả hai 1000 iteration; trả về dãy nước."""
    a = MCTSAgent(UCT(0.5), RandomRollout(), MaxN(), iterations=1000)
    b = MCTSAgent(UCT(1.4), RandomRollout(), MaxN(), iterations=1000)
    a.reset(2 * seed)
    b.reset(2 * seed + 1)
    x, o = (a, b) if seed % 2 == 0 else (b, a)
    mo_dau = random_opening(M, N, random.Random(f"tactics-{seed}"))
    return play_game(x, o, M, N, K, opening=mo_dau)["moves"]


def ung_vien_cua_van(nuoc):
    """Đi lại ván; với mỗi loại, lấy thế cờ ĐẦU TIÊN thuộc loại đó (từ nửa nước thứ 8)."""
    ung_vien = {}
    s = MNKState(M, N, K)
    for ply, mv in enumerate(nuoc):
        if ply >= 8:
            kq = phan_loai(s)
            if kq is not None and kq[0] not in ung_vien:
                ung_vien[kq[0]] = (s.copy(), kq[1], ply)
        s.play(mv)
        if s.is_terminal():
            break
    return ung_vien


def main():
    args = parse_args(__doc__, them_tham_so)
    da_co = {loai: [] for loai in CAN_CO}
    da_thay = set()                          # các bàn cờ đã lấy, để không lấy trùng
    for seed in range(args.max_games):
        if all(len(da_co[l]) >= CAN_CO[l] for l in CAN_CO):
            break
        nuoc = mot_van(seed)
        ung_vien = ung_vien_cua_van(nuoc)
        # Mỗi ván lấy TỐI ĐA MỘT thế cờ: ưu tiên loại còn thiếu nhiều nhất.
        thu_tu = sorted(ung_vien, key=lambda l: -(CAN_CO[l] - len(da_co[l])))
        for loai in thu_tu:
            s, dap_an, ply = ung_vien[loai]
            if len(da_co[loai]) >= CAN_CO[loai] or tuple(s.board) in da_thay:
                continue
            v = xac_nhan_ab(s, dap_an)
            if v is not None:
                da_co[loai].append({"category": loai, "moves": nuoc[:ply],
                                    "to_move": s.to_move, "answer": dap_an,
                                    "ab_value": v, "game_seed": seed})
                da_thay.add(tuple(s.board))
                break
        print(f"ván {seed:3d}: " + "  ".join(f"{l} {len(da_co[l])}/{CAN_CO[l]}" for l in CAN_CO))

    bo = []
    for loai in CAN_CO:
        for tc in da_co[loai]:
            bo.append({"id": f"T{len(bo) + 1:02d}", "m": M, "n": N, "k": K,
                       "ab_depth": DO_SAU_AB, **tc})
    Path(args.file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.file, "w", encoding="utf-8") as f:
        json.dump(bo, f, indent=1)
    print(f"Đã ghi {len(bo)} thế cờ vào {args.file}")


if __name__ == "__main__":
    main()