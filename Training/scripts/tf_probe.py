"""What a transformer net alone (no search) says about single positions: policy over the legal moves and the value
head at the position and after each move (both from the side to move's view, in eval units = logit x 127).

  tf_probe.py NET.pt FEN [FEN ...] [--moves "27x18,26x19"] [--top 6] [--check POL1]

--check POL1: self-test of the board / move conversion on a POL1 file (every labelled move must be legal here, and
the net's top legal move is compared with the label's best). CPU only (one net, a few positions).
"""
import argparse
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_transformer as T          # noqa: E402
from export_transformer import load_model   # noqa: E402

# geometry: square s (1..32), row (s-1)//4 from Black's side, even rows on columns 1,3,5,7, odd rows on 0,2,4,6
RC = {s: ((s - 1) // 4, 2 * ((s - 1) % 4) + (1 if ((s - 1) // 4) % 2 == 0 else 0)) for s in range(1, 33)}
SQ = {v: k for k, v in RC.items()}


def step(s, dr, dc, n=1):
    r, c = RC[s]
    return SQ.get((r + dr * n, c + dc * n))


def parse_fen(f):
    side, w, b = f.strip().split(":")
    pos = {}
    for colour, part in (("w", w[1:]), ("b", b[1:])):
        for t in filter(None, part.split(",")):
            king = t.startswith("K")
            pos[int(t.lstrip("K"))] = (colour, king)
    return side.upper(), pos


def moves(side, pos):
    """legal moves as (name, from, to, new position); captures forced, men promote and stop"""
    me = "w" if side == "W" else "b"
    fwd = -1 if me == "w" else 1
    out = []

    def jumps(s, king, cur, path, taken):
        found = False
        for dr in ((-1, 1) if king else (fwd,)):
            for dc in (-1, 1):
                o, l = step(s, dr, dc), step(s, dr, dc, 2)
                if o and l and o in cur and cur[o][0] != me and o not in taken and l not in cur:
                    nxt = dict(cur); del nxt[s]
                    r_land = RC[l][0]
                    prom = not king and ((me == "w" and r_land == 0) or (me == "b" and r_land == 7))
                    nxt[l] = (me, king or prom)
                    found = True
                    if prom:
                        done(path + [l], nxt, taken | {o})
                    else:
                        jumps(l, king, nxt, path + [l], taken | {o})
        if not found and taken:
            done(path, cur, taken)

    def done(path, cur, taken):
        p = {k: v for k, v in cur.items() if k not in taken}
        out.append(("x".join(map(str, path)), path[0], path[-1], p))

    for s, (c, king) in pos.items():
        if c == me:
            jumps(s, king, pos, [s], frozenset())
    if out:
        return out
    for s, (c, king) in pos.items():
        if c != me:
            continue
        for dr in ((-1, 1) if king else (fwd,)):
            for dc in (-1, 1):
                t = step(s, dr, dc)
                if t and t not in pos:
                    p = dict(pos); del p[s]
                    prom = not king and ((me == "w" and RC[t][0] == 0) or (me == "b" and RC[t][0] == 7))
                    p[t] = (me, king or prom)
                    out.append((f"{s}-{t}", s, t, p))
    return out


def view(side, pos):
    """mover's-view bitboards (bit i = square i + 1, the mover moving to lower squares; Black to move = the board
    turned by 180 degrees with the colours swapped)"""
    wp = bp = k = 0
    me = "w" if side == "W" else "b"
    for s, (c, king) in pos.items():
        q = s if side == "W" else 33 - s
        bit = 1 << (q - 1)
        if c == me:
            wp |= bit
        else:
            bp |= bit
        if king:
            k |= bit
    return wp, bp, k


def ft_index(side, frm, to):
    f, t = (frm, to) if side == "W" else (33 - frm, 33 - to)
    return 32 * (f - 1) + (t - 1)


def run(model, boards):
    wp, bp, k = (torch.tensor([b[i] for b in boards], dtype=torch.int64) for i in range(3))
    with torch.no_grad():
        pl, v = model(T.tokens_from_bitboards(wp, bp, k))
    return pl.float(), (v.float() * T.EVAL_SCALE if v is not None else None)


def probe(model, f, want, top):
    side, pos = parse_fen(f)
    ms = moves(side, pos)
    other = "B" if side == "W" else "W"
    boards = [view(side, pos)] + [view(other, p) for _, _, _, p in ms]
    pl, v = run(model, boards)
    idx = torch.tensor([ft_index(side, a, b) for _, a, b, _ in ms])
    pr = torch.softmax(pl[0, idx], 0)
    print(f"{f}\n  value head: {v[0]:+.0f} ({side} to move), {len(ms)} legal moves")
    order = sorted(range(len(ms)), key=lambda i: -pr[i])
    shown = [i for i in order[:top]] + [i for i in order[top:] if ms[i][0] in want]
    for i in shown:
        reply = moves(other, ms[i][3])
        cap = " (reply is a capture)" if reply and "x" in reply[0][0] else ""
        print(f"  {ms[i][0]:>10}  policy {100 * pr[i]:5.1f} %   value after it {-v[1 + i]:+5.0f}{cap}")


def check(model, path, n=3000):
    # only the first n records (at most 19 + 4 * 255 bytes each), not the whole file: a training file has tens of GB
    with open(path, "rb") as fh:
        data = fh.read(12 + n * (19 + 4 * 255))
    cnt = min(n, struct.unpack_from("<Q", data, 4)[0])
    pos_, bad, agree = 12, 0, 0
    for _ in range(cnt):
        wp, bp, k, color, mlh, res, value, nch = struct.unpack_from("<IIIbhBhB", data, pos_)
        ch = [struct.unpack_from("<BBh", data, pos_ + 19 + 4 * j) for j in range(nch)]
        pos_ += 19 + 4 * nch
        sq = lambda bb: [i + 1 for i in range(32) if bb >> i & 1]   # noqa: E731
        f = ("B" if color == -1 else "W") + ":W" + ",".join(("K" if k >> (s - 1) & 1 else "") + str(s) for s in sq(wp)) \
            + ":B" + ",".join(("K" if k >> (s - 1) & 1 else "") + str(s) for s in sq(bp))
        side, p = parse_fen(f)
        ms = moves(side, p)
        legal = {ft_index(side, a, b) for _, a, b, _ in ms}
        lab = {int(T.ENC2FT[e]): sc for e, _, sc in ch}
        if not set(lab) <= legal:
            bad += 1
            continue
        pl, _ = run(model, [view(side, p)])
        li = sorted(legal)
        best_net = li[int(pl[0, li].argmax())]
        agree += lab.get(best_net, -10 ** 6) >= max(lab.values()) - 10
    print(f"check {path}: {cnt} positions, labelled moves not legal here: {bad}, net's top move within 10 of the "
          f"best label: {agree / (cnt - bad):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("fens", nargs="*")
    ap.add_argument("--moves", default="")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    model, _, _ = load_model(a.net)
    model = model.float().eval()
    if a.check:
        check(model, a.check)
    want = set(filter(None, a.moves.split(",")))
    for f in a.fens:
        probe(model, f, want, a.top)


if __name__ == "__main__":
    main()
