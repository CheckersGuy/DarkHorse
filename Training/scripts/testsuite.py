#!/usr/bin/env python3
"""Position test suite from lost CheckerBoard games (positions where DarkHorse chose a
clearly worse move while the game could still be held).

    testsuite.py build POSITIONS SUITE [--ms 15000] [--threads 8]
        POSITIONS: lines "FEN;source;move played in the game"
        SUITE: written with a deep reference score for EVERY legal move of each
        position: "FEN;source;played;refdepth;move:score,move:score,..."
    testsuite.py run SUITE [--engine PATH] [--budgets 25000,75000,150000]
                           [--tol 20] [ENGINE_OPTION=VALUE ...]
        searches every position with each node budget (1 thread) and looks up the
        reference score of the chosen move. solved = at most TOL worse than the best
        move. Engine options e.g. value_file=/abs/net.quant (as --value_file ...).

Compare value nets: run twice, once with value_file=OLD and once without (the
embedded net). Example:
    testsuite.py run Training/testsuite/cb_losses.suite value_file=/abs/old.quant
"""
import argparse
import re
import subprocess

ENGINE = "/home/leaguerobin/DarkHorse/cmake-build-debug/MainEngine"


def norm(m):
    return re.sub(r"[x-]", "-", m)


def search(engine, fen, extra, nodes=None, ms=None, threads=1, multipv=1):
    cmd = [engine, "--search", "--position", fen, "--threads", str(threads), "--multipv", str(multipv),
           "--hash_size", "256", "--depth", "200"] + extra
    cmd += ["--time", str(ms)] if ms else ["--time", "100000", "--nodes", str(nodes)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.startswith("info depth")]
    best = re.search(r"bestmove (\S+)", out)
    res, depth = [], None
    if lines:
        depth = lines[-1].split()[2]
        for l in lines:
            if l.split()[2] == depth:
                m = re.search(r"score (-?\d+).* pv (\S+)", l)
                res.append((norm(m.group(2)), int(m.group(1))))
    return depth, res, (norm(best.group(1)) if best else None)


def build(a):
    out = open(a.suite, "w")
    out.write("# FEN;source;played in the game;reference depth;move:score,... (all legal moves,\n"
              f"# side to move's view, {a.ms / 1000:.0f} s with {a.threads} threads, DarkHorse)\n")
    for line in open(a.positions):
        if not line.strip() or line.startswith("#"):
            continue
        fen, src, played = [x.strip() for x in line.split(";")]
        depth, res, _ = search(a.engine, fen, [], ms=a.ms, threads=a.threads, multipv=40)
        moves = ",".join(f"{m}:{s}" for m, s in res)
        out.write(f"{fen};{src};{norm(played)};{depth};{moves}\n")
        out.flush()
        print(f"{src}: best {res[0][0]} {res[0][1]:+d}, played {played}, depth {depth}, {len(res)} moves", flush=True)


def run(a):
    extra = []
    for kv in a.options:
        k, v = kv.split("=", 1)
        extra += ["--" + k, v]
    budgets = [int(b) for b in a.budgets.split(",")]
    rows = []
    for line in open(a.suite):
        if line.startswith("#") or not line.strip():
            continue
        fen, src, played, depth, moves = line.strip().split(";")
        ref = {m: int(s) for m, s in (x.rsplit(":", 1) for x in moves.split(","))}
        best = max(ref.values())
        r = [src]
        for nb in budgets:
            _, _, mv = search(a.engine, fen, extra, nodes=nb)
            loss = best - ref[mv] if mv in ref else None
            r.append((mv, loss))
        rows.append(r)
    name = " ".join(a.options) or "embedded nets"
    print(f"test suite {a.suite} ({len(rows)} positions), engine {a.engine}, {name}")
    print(f"{'position':34s} " + " ".join(f"{b // 1000:>4}k nodes   " for b in budgets))
    for r in rows:
        print(f"{r[0]:34s} " + " ".join(f"{m or '?':>6} {('' if l is None else l):>5}  " for m, l in r[1:]))
    for i, nb in enumerate(budgets):
        losses = [r[i + 1][1] for r in rows if r[i + 1][1] is not None]
        solved = sum(1 for l in losses if l <= a.tol)
        print(f"{nb // 1000:>4}k nodes: solved {solved}/{len(rows)} (loss <= {a.tol}), mean loss "
              f"{sum(losses) / max(1, len(losses)):.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("positions")
    b.add_argument("suite")
    b.add_argument("--ms", type=int, default=15000)
    b.add_argument("--threads", type=int, default=8)
    b.add_argument("--engine", default=ENGINE)
    r = sub.add_parser("run")
    r.add_argument("suite")
    r.add_argument("--engine", default=ENGINE)
    r.add_argument("--budgets", default="25000,75000,150000")
    r.add_argument("--tol", type=int, default=20)
    r.add_argument("options", nargs="*")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else run(a)


if __name__ == "__main__":
    main()
