#!/usr/bin/env python3
"""Mine test-suite positions from played games (CheckerBoard PDN, Train --games_out).

    mine_suite.py collect OUT.jsonl [--pdn FILE --player NAME]... [--games FILE]... [--decisive-only]
                          [--min-pieces N] [--sample N --seed S]
        every position where the chosen side was to move (DarkHorse in PDN games, both sides
        in .games files), de-duplicated, forced moves (one legal move) skipped
    mine_suite.py screen IN.jsonl OUT.jsonl [--nodes 1000000] [--workers 4] [--min-loss 50]
        stage 1: medium search over all moves (1 thread each, lowest CPU priority); keeps the
        positions where the move played in the game is >= min-loss worse than the best move
    mine_suite.py reference IN.jsonl SUITE_PREFIX [--ms 15000,30000] [--threads 8] [--gap 50]
        stage 2: two deep searches; accepted if both give the same best move and it is at least
        `gap` better than the second best. Writes SUITE_PREFIX_tune.suite and
        SUITE_PREFIX_holdout.suite (30 % by a hash of the position: never used for decisions)
        in the format of testsuite.py (reference = the deeper search).

All stages append to their output and skip positions already done, so they can be resumed.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checkers_pdn import parse_fen, to_fen, apply, legal_moves, norm, parse_pdn, replay_moves  # noqa: E402
from testsuite import search  # noqa: E402

ENGINE = "/home/leaguerobin/DarkHorse/cmake-build-debug/MainEngine-avx512"


def done_set(path, key="fen"):
    try:
        return {json.loads(l)[key] for l in open(path) if l.strip()}
    except OSError:
        return set()


def category(ply, pieces):
    return "endgame" if pieces <= 8 else "opening" if ply < 12 else "middlegame"


def collect(a):
    seen, out = set(), []

    def add_game(fen0, moves, sides, source):
        side, b = parse_fen(fen0)
        # whole game first: an ambiguous a-b capture is resolved by the later moves
        after = replay_moves(side, b, moves)
        for i, m in enumerate(moves):
            legal = legal_moves(side, b)
            fen = to_fen(side, b)
            if side in sides and len(legal) > 1 and fen not in seen:
                seen.add(fen)
                out.append(dict(fen=fen, played=norm(m), source=f"{source} ply {i}", ply=i,
                                pieces=len(b), cat=category(i, len(b))))
            side, b = after[i]

    for path, player in zip(a.pdn or [], a.player or []):
        for gi, g in enumerate(parse_pdn(path)):
            sides = {c for c, name in (("B", g["black"]), ("W", g["white"])) if player in name}
            if sides:
                add_game(g["fen"], g["moves"], sides, f"{os.path.basename(path)} g{gi + 1}")
    bad = []
    for path in a.games or []:
        for gi, line in enumerate(open(path)):
            fen, first, moves, res = line.rstrip("\n").split(";")
            if a.decisive_only and res == "1/2":
                continue
            try:
                add_game(fen, moves.split(), {"B", "W"}, f"{os.path.basename(path)} g{gi + 1}")
            except ValueError as e:   # a game that cannot be replayed: skipped (counted)
                bad.append(f"{os.path.basename(path)} g{gi + 1}: {e}")
    if bad:
        print(f"{len(bad)} games skipped (not replayable), e.g. {bad[0]}")
    if a.min_pieces:   # e.g. 11: beyond the 10-piece endgame databases
        out = [p for p in out if p["pieces"] >= a.min_pieces]
    if a.sample and len(out) > a.sample:   # a random sample (fixed seed) of a large pool
        import random
        out = random.Random(a.seed).sample(out, a.sample)
    with open(a.out, "w") as f:
        for p in out:
            f.write(json.dumps(p) + "\n")
    cats = {}
    for p in out:
        cats[p["cat"]] = cats.get(p["cat"], 0) + 1
    print(f"{len(out)} positions ({', '.join(f'{k} {v}' for k, v in sorted(cats.items()))})")


def all_moves(fen, nodes=None, ms=None, threads=1):
    """{move: score} of every legal move (multipv over all moves) and the search depth;
    retries for a while when the engine binary is being rebuilt (it is missing meanwhile)"""
    import time
    for attempt in range(60):
        try:
            depth, res, _ = search(ENGINE, fen, [], nodes=nodes, ms=ms, threads=threads, multipv=40)
            return depth, {m: s for m, s in res}
        except OSError:
            time.sleep(5)
    raise RuntimeError("engine not available for 5 minutes")


def screen(a):
    todo = [json.loads(l) for l in open(a.inp) if l.strip()]
    done = done_set(a.out)
    todo = [p for p in todo if p["fen"] not in done]
    print(f"{len(todo)} positions to screen ({len(done)} done before)", flush=True)
    os.nice(19)  # lowest priority: the data generation keeps its CPU

    def one(p):
        depth, sc = all_moves(p["fen"], nodes=a.nodes)
        if not sc or p["played"] not in sc:
            return None
        best = max(sc.values())
        p.update(screen_depth=depth, screen_loss=best - sc[p["played"]], screen_best=max(sc, key=sc.get))
        return p

    kept = n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for p in ex.map(one, todo):
            n += 1
            if p is not None:
                p["candidate"] = p["screen_loss"] >= a.min_loss
                kept += p["candidate"]
                f.write(json.dumps(p) + "\n")
                f.flush()
            if n % 200 == 0:
                print(f"screened {n} / {len(todo)}, candidates {kept}", flush=True)
    print(f"screened {n}, candidates {kept}")


def reference(a):
    cands = [json.loads(l) for l in open(a.inp) if l.strip()]
    cands = [p for p in cands if p.get("candidate")]
    if a.max and len(cands) > a.max:   # a random sample (fixed seed): the deep search takes ~1 min each
        import random
        cands = random.Random(a.seed).sample(cands, a.max)
    log = a.prefix + "_reference.jsonl"
    done = done_set(log)
    ms = [int(x) for x in a.ms.split(",")]
    print(f"{len(cands)} candidates, {len(done)} done before", flush=True)
    os.nice(19)  # lowest priority: the data generation keeps its CPU
    with open(log, "a") as f:
        for i, p in enumerate(cands):
            if p["fen"] in done:
                continue
            runs = [all_moves(p["fen"], ms=t, threads=a.threads) for t in ms]
            bests = []
            for depth, sc in runs:
                order = sorted(sc.items(), key=lambda kv: -kv[1])
                bests.append((order[0][0], order[0][1] - (order[1][1] if len(order) > 1 else -10000), depth))
            same = len({b[0] for b in bests}) == 1
            gap_ok = all(b[1] >= a.gap for b in bests)
            depth, sc = runs[-1]
            loss = max(sc.values()) - sc.get(p["played"], -10000)
            p.update(ref_best=bests[-1][0], ref_gaps=[b[1] for b in bests], ref_depths=[b[2] for b in bests],
                     ref_loss=loss, accepted=same and gap_ok and loss >= a.gap, ref=sc, ref_depth=depth)
            f.write(json.dumps(p) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(cands)}] {p['source']}: {'ACCEPT' if p['accepted'] else 'reject'} "
                  f"best {bests[-1][0]} gaps {p['ref_gaps']} played {p['played']} loss {loss}", flush=True)
    # suite files (all accepted positions so far)
    acc = [json.loads(l) for l in open(log) if l.strip()]
    acc = [p for p in acc if p.get("accepted")]
    parts = {"tune": [], "holdout": []}
    for p in acc:
        h = int(hashlib.sha1(p["fen"].encode()).hexdigest(), 16) % 10
        parts["holdout" if h < 3 else "tune"].append(p)
    for name, ps in parts.items():
        with open(f"{a.prefix}_{name}.suite", "w") as f:
            f.write("# FEN;source;played in the game;reference depth;move:score,... (mined, mine_suite.py)\n")
            for p in ps:
                moves = ",".join(f"{m}:{s}" for m, s in sorted(p["ref"].items(), key=lambda kv: -kv[1]))
                f.write(f"{p['fen']};{p['source']} [{p['cat']}];{p['played']};{p['ref_depth']};{moves}\n")
        print(f"{a.prefix}_{name}.suite: {len(ps)} positions")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("out")
    c.add_argument("--pdn", action="append")
    c.add_argument("--player", action="append")
    c.add_argument("--games", action="append")
    c.add_argument("--decisive-only", action="store_true")
    c.add_argument("--min-pieces", type=int, default=0, help="only positions with at least N pieces")
    c.add_argument("--sample", type=int, default=0, help="keep a random sample of N positions")
    c.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("screen")
    s.add_argument("inp")
    s.add_argument("out")
    s.add_argument("--nodes", type=int, default=1_000_000)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--min-loss", type=int, default=50)
    r = sub.add_parser("reference")
    r.add_argument("inp")
    r.add_argument("prefix")
    r.add_argument("--ms", default="15000,30000")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--gap", type=int, default=50)
    r.add_argument("--max", type=int, default=0, help="search at most N candidates (random sample)")
    r.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"collect": collect, "screen": screen, "reference": reference}[a.cmd](a)


if __name__ == "__main__":
    main()
