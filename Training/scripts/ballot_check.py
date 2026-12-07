#!/usr/bin/env python3
"""Hardest 11-man ballots (Ed Gilbert's difficulty list, top 10 by |value|,
https://edgilbert.org/EnglishCheckers/11-man_difficulty_ratings_by_value.htm): static eval and
a short search per ballot, all scores from Black's view (positive = good for Black, like Gilbert's
sign). Forced moves after the two ballot moves are played first (the engine would play them without
searching); the first position with a choice is evaluated.

    python3 scripts/ballot_check.py [--engine cmake-build-debug/MainEngine-avx512] [--time 100]
        [--nodes N] [-- ENGINE OPTIONS...]     e.g. -- --value_file /abs/NET.quant
--nodes N: node-limited searches instead of --time (reproducible, independent of the machine's load;
~400000 nodes = 100 ms on the owner's PC, 1 thread).

Reference (2026-12-05, embedded nets, MainEngine-avx512, 100 ms, 1 thread; static / search / best):
  2493 -33/-75 16-20, 1129 +108/+141 9-13, 1396 +34/+58 27-18, 1315 +34/+70 27-18,
  1391 +148/+59 27-18, 374 -48/-97 6-9, 2238 +35/+66 27-18, 1390 +94/+103 27-18,
  1313 +94/+103 27-18, 2093 -69/-119 8-12.
1396/1315 and 1390/1313 reach the same position after the forced exchange (100 ms scores of one
position differed by ~12 between runs: timing noise).
"""
import argparse
import json
import os
import re
import subprocess
import sys

# ballot number, removed black man, removed white man, black move, white move, Gilbert's value
BALLOTS = [(2493, 6, 21, "12-16", "22-18", -158.3), (1129, 8, 26, "11-15", "21-17", 156.2),
           (1396, 9, 25, "11-16", "23-19", 125.4), (1315, 11, 25, "9-14", "23-18", 123.2),
           (1391, 8, 25, "12-16", "23-19", 120.5), (374, 5, 24, "9-14", "28-24", -114.7),
           (2238, 11, 22, "12-16", "23-19", 112.7), (1390, 9, 25, "12-16", "23-19", 112.6),
           (1313, 12, 25, "9-14", "23-18", 112.3), (2093, 6, 21, "12-16", "24-20", -103.9)]

ap = argparse.ArgumentParser()
ap.add_argument("--engine", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "..", "..", "cmake-build-debug", "MainEngine-avx512"))
ap.add_argument("--time", type=int, default=100)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--nodes", type=int, default=0, help="node limit per search instead of --time")
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]
eng = os.path.abspath(a.engine)


def run(args):
    return subprocess.run([eng] + args + extra, capture_output=True, text=True,
                          cwd=os.path.dirname(eng)).stdout


def analyze(fen):
    return json.loads([l for l in run(["--analyze", "--position", fen]).splitlines() if l.startswith("{")][-1])


print(f"{'ballot':>6} {'Gilbert':>8}  {'forced':8} {'static':>6} {'search':>6} {'depth':>5}  best   pv")
for n, rb, rw, mb, mw, g in BALLOTS:
    B, W = set(range(1, 13)) - {rb}, set(range(21, 33)) - {rw}
    f, t = map(int, mb.split("-")); B = B - {f} | {t}
    f, t = map(int, mw.split("-")); W = W - {f} | {t}
    fen = "B:W" + ",".join(map(str, sorted(W))) + ":B" + ",".join(map(str, sorted(B)))
    forced = []
    while True:
        an = analyze(fen)
        if len(an["moves"]) != 1:
            break
        m = an["moves"][0]
        forced.append(f"{m['from']}{'x' if m['captures'] else '-'}{m['to']}")
        fen = m["child_fen"]
    sgn = 1 if fen.startswith("B") else -1
    limit = ["--time", "100000", "--nodes", str(a.nodes)] if a.nodes else ["--time", str(a.time)]
    out = run(["--search", "--position", fen, "--threads", str(a.threads)] + limit)
    infos = [l for l in out.splitlines() if l.startswith("info depth")]
    bm = re.search(r"bestmove (\S+) score (-?\d+)", out)
    if not infos or not bm:
        sys.exit(f"ballot {n}: no search output")
    depth = re.search(r"depth (\d+)", infos[-1]).group(1)
    pv = " ".join(infos[-1].split(" pv ")[1].split()[:6])
    print(f"{n:6d} {g:8.1f}  {' '.join(forced) or '-':8} {sgn * an['value']:6d} {sgn * int(bm.group(2)):6d} "
          f"{depth:>5}  {bm.group(1):6} {pv}")
    print(f"{'':16}{fen}")
