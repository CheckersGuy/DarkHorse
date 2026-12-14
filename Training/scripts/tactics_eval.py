#!/usr/bin/env python3
"""Tactics test set: "only move" positions of a POL1 validation file and how often a player finds the move.

A position is in the set when (by its labels, every quiet move searched with the usual node budget) the best move
is better than every other move by at least GAP points (scores clamped to +-500 as in the regret), with >= 9 pieces
(below that the alpha-beta engines play from the database) and >= 2 legal moves. "Hidden": the subset whose best
move a 1-ply alpha-beta search (every child searched to depth 1, i.e. root depth 2) does not pick.

  tactics_eval.py build VAL.pol1 OUT [--gap 100] [--n 20000] [--seed 1]  -> OUT.pol1, OUT.fen, OUT.json
  tactics_eval.py engine OUT --depths 0,1,2,3 [--procs 14] [--engine MainEngine] [--tb DIR]
        alpha-beta "children at depth k" = each move searched to depth k (k = 0: quiescence only; about a root
        search of depth k + 1); cached as OUT.ab<k>.txt
  tactics_eval.py nets OUT [--net CKPT] [--device cuda]
        the transformer (policy head, one evaluation) and the embedded NNUE policy net, via train_transformer.evaluate
  tactics_eval.py report OUT                                 -> the table (all / hidden)
Metrics as train_transformer.py: top1 = the chosen move within 10 points of the best label, regret = best label -
label of the chosen move, blunder = regret > 50.
"""
import argparse
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

MAGIC = b"1LOP"   # u32 0x504F4C31 little-endian
TIE, BLUNDER = 10.0, 50.0


def read_pol1(path):
    data = open(path, "rb").read()
    assert data[:4] == MAGIC, "not a POL1 file"
    count = struct.unpack_from("<Q", data, 4)[0]
    pos, recs = 12, []
    for _ in range(count):
        wp, bp, k, color, mlh, result, value, n = struct.unpack_from("<IIIbhBhB", data, pos)
        start = pos
        pos += 19
        ch = [struct.unpack_from("<BBh", data, pos + 4 * j) for j in range(n)]
        pos += 4 * n
        recs.append(dict(wp=wp, bp=bp, k=k, color=color, value=value, ch=ch, raw=data[start:pos]))
    assert pos == len(data), f"size mismatch: parsed {pos} of {len(data)} bytes"
    return recs


def fen(r):
    def sq(bb):
        return ",".join(("K" if r["k"] >> i & 1 else "") + str(i + 1) for i in range(32) if bb >> i & 1)
    return ("B" if r["color"] == -1 else "W") + ":W" + sq(r["wp"]) + ":B" + sq(r["bp"])


def clamp(s):
    return max(-500, min(500, s))


def scores(r):
    return {enc: clamp(s) for enc, cap, s in r["ch"]}


def rec_key(r):
    return (bin(r["wp"] | r["bp"]).count("1"), tuple(sorted((e, clamp(s)) for e, _, s in r["ch"])))   # the loader rescales decisive scores


def metrics(rows):
    """rows: list of regrets -> dict"""
    n = len(rows)
    if not n:
        return {"n": 0}
    return {"n": n, "top1": sum(x <= TIE for x in rows) / n, "regret": sum(rows) / n,
            "blunder": sum(x > BLUNDER for x in rows) / n}


def cmd_build(a):
    recs = read_pol1(a.val)
    pick = []
    for i, r in enumerate(recs):
        if len(r["ch"]) < 2 or bin(r["wp"] | r["bp"]).count("1") < 9 or any(c for _, c, _ in r["ch"]):
            continue
        s = sorted(scores(r).values(), reverse=True)
        if s[0] - s[1] >= a.gap:
            pick.append(i)
    rng = random.Random(a.seed)
    sel = sorted(rng.sample(pick, min(a.n, len(pick))))
    with open(a.out + ".pol1", "wb") as f:
        f.write(MAGIC + struct.pack("<Q", len(sel)))
        for i in sel:
            f.write(recs[i]["raw"])
    with open(a.out + ".fen", "w") as f:
        for i in sel:
            f.write(fen(recs[i]) + "\n")
    eligible = sum(1 for r in recs if len(r["ch"]) >= 2 and bin(r["wp"] | r["bp"]).count("1") >= 9)
    info = {"source": a.val, "gap": a.gap, "positions": len(recs), "eligible_9plus_2moves": eligible,
            "only_move": len(pick), "selected": len(sel), "seed": a.seed}
    json.dump(info, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(info), flush=True)


LINE = re.compile(r"^-?\d+ \d+( -?\d+)*$")


def run_engine(engine, fens, depth, tb, procs):
    parts = [fens[i::procs] for i in range(procs)]
    jobs = []
    for p in parts:
        f = tempfile.NamedTemporaryFile("w", delete=False, suffix=".fen")
        f.write("\n".join(p) + "\nterminate\n")
        f.close()
        args = [engine, "--eval-loop", "--children", "--children_no_root", "--depth", str(depth),
                "--nodes", "100000000"]
        if tb:
            args += ["--tb_path", tb, "--tb_pieces", "8"]
        jobs.append((open(f.name), f.name, subprocess.Popen(args, stdin=open(f.name), stdout=subprocess.PIPE,
                                                            stderr=subprocess.DEVNULL, text=True,
                                                            cwd=os.path.dirname(engine))))
    outs = []
    for fh, name, pr in jobs:
        out, _ = pr.communicate()
        os.unlink(name)
        outs.append([l for l in out.splitlines() if LINE.match(l.strip())])
    lines = [None] * len(fens)
    for j, o in enumerate(outs):
        assert len(o) == len(parts[j]), f"engine part {j}: {len(o)} answers for {len(parts[j])} positions"
        for t, l in enumerate(o):
            lines[j + procs * t] = l
    return lines


def chosen_from_line(l):
    v = list(map(int, l.split()))
    n = v[1]
    moves = [(v[2 + 3 * i], v[4 + 3 * i]) for i in range(n)]
    best = max(s for _, s in moves)
    return next(e for e, s in moves if s == best), {e for e, _ in moves}


def cmd_engine(a):
    fens = open(a.out + ".fen").read().split()
    recs = read_pol1(a.out + ".pol1")
    engine = os.path.abspath(a.engine)
    for d in map(int, a.depths.split(",")):
        path = f"{a.out}.ab{d}.txt"
        if not os.path.exists(path):
            lines = run_engine(engine, fens, d, a.tb, a.procs)
            open(path, "w").write("\n".join(lines) + "\n")
        lines = open(path).read().splitlines()
        bad = sum(1 for r, l in zip(recs, lines) if chosen_from_line(l)[1] != set(scores(r)))
        print(f"children at depth {d}: {len(lines)} answers, move sets differing from the labels: {bad}", flush=True)


def cmd_nets(a):
    import torch
    import train_transformer as T
    from export_transformer import load_model
    dev = a.device
    model, _, _ = load_model(a.net)
    model = model.to(dev)
    refs = T.load_refs(dev, value=False)
    loader = T.make_loader(a.out + ".pol1", 250, 0, False, dev)   # (250 divides the 20,000: a short last batch is dropped)
    res = {}
    recs = read_pol1(a.out + ".pol1")
    # per-position regrets (for the hidden subset): run the same terms row by row
    # the loader does not keep the file order: each row is matched to its record by pieces + (move, label) pairs
    slots = {}
    for i, r in enumerate(recs):
        slots.setdefault(rec_key(r), []).append(i)
    order = []
    per = {"transformer": [], "embedded NNUE": []}
    with torch.no_grad():
        for ev, bk, x, q, m in loader:
            for xi, qi, mi in zip(x.cpu(), q.cpu(), m.cpu()):
                e = mi.nonzero().view(-1).tolist()
                order.append(slots[(int(xi.sum()), tuple((k, clamp(int(qi[k]))) for k in e))].pop())
            pl_, _ = model(T.tokens_from_inputs(x))
            outs = {"transformer": pl_.float()}
            blocks = T.E.bucket_blocks_gpu(bk, 128)
            pr = refs["policy"].forward(x, bk, blocks).float()
            outs["embedded NNUE"] = T.enc_to_ft(pr, T.E.NEG) if model.head == "ft" else pr
            qq, mm = (T.enc_to_ft(q, 0.0), T.enc_to_ft(m, False)) if model.head == "ft" else (q, m)
            for name, lg in outs.items():
                _, regret = T.policy_terms(lg, qq, mm)
                per[name] += regret.cpu().tolist()
    assert sorted(order) == list(range(len(recs))), "rows not matched one to one"
    for name, r in per.items():
        assert len(r) == len(recs), (name, len(r), len(recs))
        res[name] = [0.0] * len(recs)
        for j, i in enumerate(order):
            res[name][i] = r[j]
    json.dump(res, open(a.out + (f".nets.{a.tag}.json" if a.tag else ".nets.json"), "w"))
    for name, r in res.items():
        print(name, metrics(r), flush=True)


def cmd_report(a):
    recs = read_pol1(a.out + ".pol1")
    info = json.load(open(a.out + ".json"))
    regrets = {}
    for d in range(0, 8):
        path = f"{a.out}.ab{d}.txt"
        if os.path.exists(path):
            lines = open(path).read().splitlines()
            regrets[f"alpha-beta, children at depth {d}"] = [
                max(scores(r).values()) - scores(r)[chosen_from_line(l)[0]] for r, l in zip(recs, lines)]
    if os.path.exists(a.out + ".nets.json"):
        for name, r in json.load(open(a.out + ".nets.json")).items():
            regrets[name + " (policy alone)"] = r
    hid_key = "alpha-beta, children at depth 1"
    hidden = [i for i, x in enumerate(regrets.get(hid_key, [])) if x > TIE]
    print(f"set: {info['selected']:,} of {info['only_move']:,} only-move positions (gap >= {info['gap']}, 9+ pieces) "
          f"among {info['eligible_9plus_2moves']:,} eligible of {info['positions']:,}; hidden (missed by "
          f"{hid_key}): {len(hidden):,}")
    print(f"{'player':44s} {'top1':>7s} {'regret':>7s} {'blunder':>8s} | hidden: {'top1':>7s} {'regret':>7s}")
    for name, r in regrets.items():
        m, h = metrics(r), metrics([r[i] for i in hidden])
        hs = f"{h['top1']:7.3f} {h['regret']:7.1f}" if h["n"] else f"{'-':>7s} {'-':>7s}"
        print(f"{name:44s} {m['top1']:7.3f} {m['regret']:7.1f} {m['blunder']:8.3f} | hidden: {hs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("val")
    b.add_argument("out")
    b.add_argument("--gap", type=int, default=100)
    b.add_argument("--n", type=int, default=20000)
    b.add_argument("--seed", type=int, default=1)
    e = sub.add_parser("engine")
    e.add_argument("out")
    e.add_argument("--depths", default="0,1,2,3")
    e.add_argument("--procs", type=int, default=14)
    e.add_argument("--engine", default=os.path.join(ROOT, "cmake-build-debug", "MainEngine"))
    e.add_argument("--tb", default=os.path.join(ROOT, "Training", "TableBases", "kr_wld8"))
    n = sub.add_parser("nets")
    n.add_argument("out")
    n.add_argument("--net", default=os.path.join(ROOT, "Training", "Networks", "tf8x512_vs_1b_snap", "step487535.pt"))
    n.add_argument("--device", default="cuda")
    n.add_argument("--tag", default="", help="write OUT.nets.TAG.json (e.g. one per checkpoint) instead of OUT.nets.json")
    r = sub.add_parser("report")
    r.add_argument("out")
    a = ap.parse_args()
    {"build": cmd_build, "engine": cmd_engine, "nets": cmd_nets, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
