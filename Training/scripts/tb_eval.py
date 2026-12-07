#!/usr/bin/env python3
"""How well does a value net judge tablebase positions (<= 8 pieces)? Compares the net's static eval
(engine arithmetic, no database) with the exact result of the 8-piece database.

    python3 scripts/tb_eval.py [--n 60000] [--net NAME=ENGINE[:VALUE_FILE] ...]

Default nets: the embedded value net (MainEngine-avx512). Example with a residual net:
    --net res8=MainEngine-avx512-res8:Networks/value2048_res8_ft8_998.5M_2.quant
Positions: the first --n positions with <= 8 pieces of the validation file; exact result (side to move):
engine --eval-loop with the database (database positions are answered directly: 0 / +-10000);
positions with a capture pending (not a database answer) are skipped. Static eval: engine --analyze
without the database ("value", side to move). A judgement counts as right when the eval has the sign
of the result with |eval| > MARGIN for wins / losses, and |eval| <= MARGIN for draws.
"""
import argparse
import collections
import json
import os
import struct
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.path.join(ROOT, "cmake-build-debug")
TB = os.path.join(ROOT, "Training", "TableBases", "kr_wld8")
ap = argparse.ArgumentParser()
ap.add_argument("--val", default=os.path.join(ROOT, "TrainingData", "new.val.children.samples"))
ap.add_argument("--n", type=int, default=60000)
ap.add_argument("--margin", type=int, default=50)
ap.add_argument("--net", action="append", default=[], help="NAME=ENGINE[:VALUE_FILE]")
a = ap.parse_args()
nets = a.net or ["embedded=MainEngine-avx512"]


def fen_of(wp, bp, k, c):
    sq = lambda bits: [s + 1 for s in range(32) if bits >> s & 1]
    side = lambda bits: ",".join(("K" if k >> (s - 1) & 1 else "") + str(s) for s in sq(bits))
    return f"{'W' if c == 1 else 'B'}:W{side(wp)}:B{side(bp)}"


# positions with <= 8 pieces, with material from the side to move's view
pos = []
with open(a.val, "rb") as f:
    f.read(12)
    while len(pos) < a.n:
        h = f.read(19)
        if len(h) < 19:
            break
        wp, bp, k, c, m, r, v, n = struct.unpack("<IIIbhbhB", h)
        f.read(4 * n)
        if bin(wp | bp).count("1") <= 8:
            own, opp = (wp, bp) if c == 1 else (bp, wp)
            mat = (bin(own & ~k).count("1"), bin(own & k).count("1"), bin(opp & ~k).count("1"), bin(opp & k).count("1"))
            pos.append((fen_of(wp, bp, k, c), mat))
fens = "".join(p[0] + "\n" for p in pos)


def run(cmd):
    return subprocess.run(cmd, input=fens, capture_output=True, text=True, cwd=BUILD).stdout.splitlines()


# exact results from the database (side to move); 0 / +-10000 only for database answers
out = [l for l in run(["./MainEngine-avx512", "--eval-loop", "--no_mlh", "--nodes", "100", "--tb_path", TB,
                       "--tb_pieces", "8"]) if l.strip().lstrip("-").isdigit()]
assert len(out) == len(pos), (len(out), len(pos))
exact = []
for v in map(int, out):
    exact.append("W" if v == 10000 else "L" if v == -10000 else "D" if v == 0 else None)

for spec in nets:
    name, rest = spec.split("=", 1)
    exe, _, vf = rest.partition(":")
    cmd = ["./" + exe, "--analyze"] + (["--value_file", os.path.join(ROOT, "Training", vf) if not vf.startswith("/") else vf] if vf else [])
    vals = [json.loads(l)["value"] for l in run(cmd) if l.startswith("{")]
    assert len(vals) == len(pos), (name, len(vals), len(pos))
    by = collections.defaultdict(lambda: [0, 0, 0.0])          # key -> [count, right, sum of eval]
    for (fen, mat), e, val in zip(pos, exact, vals):
        if e is None:
            continue
        right = (val > a.margin) if e == "W" else (val < -a.margin) if e == "L" else (abs(val) <= a.margin)
        diff = (mat[0] + mat[1]) - (mat[2] + mat[3])
        keys = [("all", e), ("result", e),
                ("pieces", f"{mat[0] + mat[1]} vs {mat[2] + mat[3]}", e),
                ("trivial", "ahead >= 2 pieces" if diff >= 2 else "behind >= 2 pieces" if diff <= -2 else "level or 1 apart", e)]
        for key in keys:
            b = by[key]; b[0] += 1; b[1] += right; b[2] += val
    print(f"\n=== {name} ({exe}{' ' + vf if vf else ''}): static eval vs 8-piece database, margin {a.margin}")
    tot = sum(by[("all", r)][0] for r in "WDL"); ok = sum(by[("all", r)][1] for r in "WDL")
    print(f"all database positions: {tot}, judged right {100 * ok / max(1, tot):.1f} %")
    for r, label in (("W", "won"), ("D", "drawn"), ("L", "lost")):
        c, rt, s = by[("result", r)]
        if c:
            print(f"  {label:6s} {c:7d}  right {100 * rt / c:5.1f} %  mean eval {s / c:+7.1f}")
    print("  by material difference:")
    for grp in ("ahead >= 2 pieces", "level or 1 apart", "behind >= 2 pieces"):
        for r, label in (("W", "won"), ("D", "drawn"), ("L", "lost")):
            c, rt, s = by[("trivial", grp, r)]
            if c >= 100:
                print(f"    {grp:20s} {label:6s} {c:7d}  right {100 * rt / c:5.1f} %  mean eval {s / c:+7.1f}")
    print("  by pieces (side to move vs opponent), groups with >= 300 positions:")
    rows = sorted({k[1] for k in by if k[0] == "pieces"}, key=lambda s: tuple(int(x) for x in s.split(" vs ")))
    for p in rows:
        parts = []
        for r in "WDL":
            c, rt, s = by[("pieces", p, r)]
            if c >= 300:
                parts.append(f"{ {'W': 'won', 'D': 'drawn', 'L': 'lost'}[r]} {c} ({100 * rt / c:.0f} % right, {s / c:+.0f})")
        if parts:
            print(f"    {p:7s}  " + ";  ".join(parts))
