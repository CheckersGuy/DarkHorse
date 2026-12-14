#!/usr/bin/env python3
"""Policy label depth on chosen positions: every move searched at several node budgets, judged against a deep reference.

  label_depth_check.py pick VAL.pol1 OUT --min-pieces 19 --n 3000 [--seed 1]   -> OUT.fen (quiet, >= 2 moves)
  label_depth_check.py label OUT --nodes 2500,10000,50000 [--first N] [--procs 4]  -> OUT.n<NODES>.txt
        (engine --eval-loop --children --children_no_root --label_finish 300 = the relabelling's settings)
  label_depth_check.py report OUT --ref 200000 [--ref2 1000000]
Metrics per budget against the reference (scores clamped +-500): top1 = the budget's best move within 10 of the
reference's best, regret = mean reference loss of the budget's best move, blunder = regret > 50.
"""
import argparse
import os
import random
import subprocess
import sys
import struct
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tactics_eval as T  # noqa: E402


def cmd_pick(a):
    recs = T.read_pol1(a.val)
    ok = [r for r in recs if len(r["ch"]) >= 2 and a.min_pieces <= bin(r["wp"] | r["bp"]).count("1") <= a.max_pieces
          and not any(c for _, c, _ in r["ch"])]
    rng = random.Random(a.seed)
    sel = rng.sample(ok, min(a.n, len(ok)))
    open(a.out + ".fen", "w").write("".join(T.fen(r) + "\n" for r in sel))
    open(a.out + ".old", "w").write("".join(" ".join(f"{e} {s}" for e, _, s in r["ch"]) + "\n" for r in sel))
    with open(a.out + ".old.pol1", "wb") as f:   # the picked records with their 1B-set labels
        f.write(T.MAGIC + struct.pack("<Q", len(sel)) + b"".join(r["raw"] for r in sel))
    print(f"{len(ok):,} candidates, {len(sel):,} picked", flush=True)


def run(fens, nodes, procs, engine, tb):
    parts = [fens[i::procs] for i in range(procs)]
    jobs = []
    for p in parts:
        f = tempfile.NamedTemporaryFile("w", delete=False, suffix=".fen")
        f.write("\n".join(p) + "\nterminate\n")
        f.close()
        args = [engine, "--eval-loop", "--children", "--children_no_root", "--label_finish", "300",
                # the relabelling's piece-dependent budget (>= 17 / 13-16 / 9-12 / <= 8 pieces), scaled
                "--nodes_phase", ",".join(str(nodes * k // 2500) for k in (2500, 2500, 1500, 750))]
        if tb:
            args += ["--tb_path", tb, "--tb_pieces", "9", "--tb_cache", "100"]
        jobs.append((f.name, subprocess.Popen(args, stdin=open(f.name), stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, text=True, cwd=os.path.dirname(engine))))
    outs = []
    for name, pr in jobs:
        out, _ = pr.communicate()
        os.unlink(name)
        outs.append([l for l in out.splitlines() if T.LINE.match(l.strip())])
    lines = [None] * len(fens)
    for j, o in enumerate(outs):
        assert len(o) == len(parts[j]), f"part {j}: {len(o)} answers for {len(parts[j])}"
        for t, l in enumerate(o):
            lines[j + procs * t] = l
    return lines


def cmd_label(a):
    fens = open(a.out + ".fen").read().split()
    if a.first:
        fens = fens[:a.first]
    for n in map(int, a.nodes.split(",")):
        path = f"{a.out}.n{n}.txt"
        if os.path.exists(path):
            continue
        lines = run(fens, n, a.procs, os.path.abspath(a.engine), a.tb)
        open(path, "w").write("\n".join(lines) + "\n")
        print(f"{n} nodes: {len(lines)} positions", flush=True)


def cmd_pol1(a):
    old = T.read_pol1(a.out + ".old.pol1")
    lines = open(f"{a.out}.n{a.nodes}.txt").read().splitlines()
    with open(f"{a.out}.n{a.nodes}.pol1", "wb") as f:
        f.write(T.MAGIC + struct.pack("<Q", len(lines)))
        for r, l in zip(old, lines):
            v = list(map(int, l.split()))
            ch = [(v[2 + 3 * i], v[3 + 3 * i], max(-32000, min(32000, v[4 + 3 * i]))) for i in range(v[1])]
            assert sorted(e for e, _, _ in ch) == sorted(e for e, _, _ in r["ch"]), "move sets differ"
            f.write(struct.pack("<IIIbhBhB", r["wp"], r["bp"], r["k"], r["color"], 0, 0, max(s for _, _, s in ch),
                                len(ch)) + b"".join(struct.pack("<BBh", *c) for c in ch))
    print(f"{len(lines)} records written", flush=True)


def moves(line):
    v = list(map(int, line.split()))
    return {v[2 + 3 * i]: T.clamp(v[4 + 3 * i]) for i in range(v[1])}


def cmd_report(a):
    def load(n):
        p = f"{a.out}.n{n}.txt"
        return [moves(l) for l in open(p).read().splitlines()] if os.path.exists(p) else None
    old = [dict((int(x), T.clamp(int(y))) for x, y in zip(*[iter(l.split())] * 2))
           for l in open(a.out + ".old").read().splitlines()]
    budgets = sorted(int(f.split(".n")[-1][:-4]) for f in os.listdir(os.path.dirname(os.path.abspath(a.out)))
                     if f.startswith(os.path.basename(a.out) + ".n") and f.endswith(".txt"))
    for ref in [a.ref] + ([a.ref2] if a.ref2 else []):
        R = load(ref)
        if R is None:
            continue
        n = len(R)
        print(f"reference {ref:,} nodes per move ({n:,} positions)")
        print(f"  {'labels':28s} {'top1':>6s} {'regret':>7s} {'blunder':>8s}")
        rows = [("1B set's label (Nov., 2.5k)", old[:n])] + [(f"{b:,} nodes", load(b)[:n]) for b in budgets
                                                               if b != ref and len(load(b)) >= n]
        for name, L in rows:
            reg = []
            for m, r in zip(L, R):
                assert set(m) == set(r), "move sets differ"
                best = max(m.values())
                pick = next(e for e, s in m.items() if s == best)
                reg.append(max(r.values()) - r[pick])
            print(f"  {name:28s} {sum(x <= T.TIE for x in reg) / n:6.3f} {sum(reg) / n:7.2f} "
                  f"{sum(x > T.BLUNDER for x in reg) / n:8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("val"); p.add_argument("out")
    p.add_argument("--min-pieces", type=int, default=19); p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--max-pieces", type=int, default=24)
    l = sub.add_parser("label")
    l.add_argument("out"); l.add_argument("--nodes", default="2500,10000,50000")
    l.add_argument("--first", type=int, default=0); l.add_argument("--procs", type=int, default=4)
    l.add_argument("--engine", default=os.path.join(ROOT, "cmake-build-debug", "MainEngine"))
    l.add_argument("--tb", default=os.path.join(ROOT, "Training", "TableBases", "kr_wld9"),
                   help="9-piece database as in the relabelling ('' = none)")
    w = sub.add_parser("pol1", help="OUT.n<NODES>.pol1: the picked positions with these move scores (value = best)")
    w.add_argument("out"); w.add_argument("--nodes", type=int, required=True)
    r = sub.add_parser("report")
    r.add_argument("out"); r.add_argument("--ref", type=int, default=200000); r.add_argument("--ref2", type=int, default=0)
    a = ap.parse_args()
    {"pick": cmd_pick, "label": cmd_label, "report": cmd_report, "pol1": cmd_pol1}[a.cmd](a)


if __name__ == "__main__":
    main()
