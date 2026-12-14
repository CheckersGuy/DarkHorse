#!/usr/bin/env python3
"""Follows a CheckerBoard engine match (read only): one line per finished game.
usage: cb_follow.py [replay]   (replay: print every finished game once and exit)"""
import re, sys, time, math, os
D = "/mnt/c/Users/leagu/Documents/Martin Fierz/CheckerBoard/games/matches/"
ME = "DarkHorse-MCTS"
def num(x):
    return float(x[:-1]) * 1e3 if x.endswith("k") else float(x[:-1]) * 1e6 if x.endswith("M") else float(x)
def read(name):
    for _ in range(5):
        try:
            return open(D + name, encoding="latin-1").read()
        except OSError:
            time.sleep(0.5)
    return ""
def results():
    """per-game results from engine 1's view, in game order, from match_progress.txt ('  1:==  2:+-' ...)"""
    out = []
    for b, r in re.findall(r"(\d+):([+=\-?]*)", read("match_progress.txt")):
        out += [(int(b), c) for c in r]
    return out
def games():
    """the log split into finished games: (header, lines)"""
    out, cur = [], []
    for l in read("matchlog.txt").splitlines():
        if l.startswith("---------- end of match"):
            out.append((l, cur)); cur = []
        elif l.strip():
            cur.append(l)
    return out
def elo(w, d, l):
    n = w + d + l
    if n == 0: return "n/a"
    s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0 - s) ** 2) / n / n
    if s <= 0 or s >= 1: return "n/a"
    if w + l == 0: return "+-0 (no decisive game yet)"
    e = -400 * math.log10(1 / s - 1)
    lo, hi = max(1e-6, s - 1.96 * math.sqrt(var)), min(1 - 1e-6, s + 1.96 * math.sqrt(var))
    return f"{e:+.1f} (95 % {-400 * math.log10(1 / lo - 1):+.0f}..{-400 * math.log10(1 / hi - 1):+.0f})"
def describe(k, head, lines, res):
    me_first = None; mine = []; theirs = []; warn = set(); proven = 0; t_me = []; t_op = []; plies = 0
    for i, l in enumerate(lines):
        m = re.match(r"(.*?) played (\S+); Times \(clock, given to engine, used\): ([\d.]+), ([\d.]+), ([\d.]+)", l)
        if not m: continue
        plies += 1
        is_me = m[1].startswith(ME)
        if me_first is None: me_first = is_me
        a = lines[i + 1] if i + 1 < len(lines) and lines[i + 1].startswith("analysis:") else ""
        if is_me:
            if "NO GPU" in a: warn.add("NO GPU SEARCH")
            if "NO DATABASE" in a: warn.add("NO DATABASE")
            s = re.search(r"score (-?\d+)(?: \((.*?)\))?\s+q \S+\s+depth ([\d.]+)/(\d+)\s+([\d.]+) s\s+evals (\S+) \((\S+)/s\)\s+nodes (\S+)", a)
            if s and "forced move" not in a:
                if s[2]: proven += 1
                mine.append((int(s[1]), float(s[3]), float(s[5]), num(s[6]), num(s[7])))
                t_me.append(float(m[5]))
        else:
            s = re.search(r"value=(-?\d+),\s+depth (\d+)", a)
            if s and float(m[5]) > 0.05:
                theirs.append(int(s[1])); t_op.append(float(m[5]))
    b = re.search(r"game (\d+): (.*)", head)
    word = {"+": "WIN", "-": "LOSS", "=": "draw", "?": "unknown"}.get(res, res)
    out = f"game {k}: {word} as {'Black' if me_first else 'White'} | {b[2][:28] if b else ''} | {plies} plies"
    if mine:
        sc = [x[0] for x in mine]; full = [x for x in mine if x[2] >= 0.3] or mine
        out += (f" | DarkHorse score last {sc[-1]:+d}, range {min(sc):+d}..{max(sc):+d}; depth {sum(x[1] for x in full) / len(full):.1f};"
                f" {sum(x[4] for x in full) / len(full) / 1000:.1f}k evals/s; {sum(t_me) / len(t_me):.2f} s/move")
        if proven: out += f"; {proven} moves with a proven result"
    if theirs:
        out += f" | Kingsrow value last {theirs[-1]:+d}, range {min(theirs):+d}..{max(theirs):+d}; {sum(t_op) / len(t_op):.2f} s/move"
    if warn: out += " | WARNING: " + ", ".join(sorted(warn))
    return out
def total(res):
    w, d, l = (sum(1 for _, c in res if c == x) for x in "+=-")
    pairs = {}
    for b, c in res: pairs.setdefault(b, []).append(c)
    pen = [0] * 5
    for v in pairs.values():
        if len(v) == 2 and all(c in "+=-" for c in v):
            pen[sum({"+": 2, "=": 1, "-": 0}[c] for c in v)] += 1
    return (f"MATCH after {len(res)} games: wins {w}, draws {d}, losses {l} | score {100 * (w + 0.5 * d) / max(1, w + d + l):.1f} % | "
            f"Elo {elo(w, d, l)} | ballot pairs (LL LD DD/WL WD WW) {pen}")
def main():
    replay = len(sys.argv) > 1 and sys.argv[1] == "replay"
    res, gs = results(), games()
    done = 0 if replay else min(len(res), len(gs))
    if not replay:
        print("following; " + total(res), flush=True)
    quiet = time.time()
    while True:
        res, gs = results(), games()
        n = min(len(res), len(gs))
        if n < done:  # a new match was started
            done = 0; print("NEW MATCH detected", flush=True)
        while done < n:
            print(describe(done + 1, gs[done][0], gs[done][1], res[done][1]) + "\n" + total(res[:done + 1]), flush=True)
            done += 1; quiet = time.time()
        if replay: return
        if time.time() - quiet > 900:
            print(f"no finished game for 15 minutes (match paused or ended?); {total(res)}", flush=True); quiet = time.time()
        time.sleep(5)
main()
