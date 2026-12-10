#!/usr/bin/env python3
"""Independent check of a BookGen tree: negamax values and drop-out expansion costs.

  BookGen dump WORK ROOTS [settings] > dump.txt
  python3 bookgen_check.py dump.txt [ply_cost=1] [units_per_ply=10] [max_ply=60] [min_pieces=12] [max_abs=400]
"""
import heapq
import sys

args = dict(a.split("=") for a in sys.argv[2:])
PLY = float(args.get("ply_cost", 1)); UNITS = float(args.get("units_per_ply", 10))

roots, nodes = [], {}
for line in open(sys.argv[1]):
    t = line.split()
    if t[0] == "root":
        roots.append((t[1], int(t[2]), float(t[3]) if len(t) > 3 else 0.0))
        continue
    fen, exp, val, cost, ply, free, pieces = t[1], t[2] == "1", int(t[3]), float(t[4]), int(t[5]), int(t[6]), int(t[7])
    edges = [(t[i], int(t[i + 1])) for i in range(8, len(t), 2)]
    nodes[fen] = dict(exp=exp, val=val, cost=cost, ply=ply, free=free, edges=edges)

# negamax (expanded children by value, others by their search score); cycles are rare: memo + on-stack guard
memo, on = {}, set()
def value(f):
    if f in memo:
        return memo[f]
    n = nodes[f]
    on.add(f)
    best = -13000 if not n["edges"] else -10**9
    for c, sc in n["edges"]:
        if c in nodes and nodes[c]["exp"] and c not in on:
            v = -value(c)
        else:
            v = sc
        best = max(best, v)
    on.discard(f)
    memo[f] = best
    return best

sys.setrecursionlimit(100000)
bad_val = sum(1 for f, n in nodes.items() if n["exp"] and value(f) != n["val"])

# Dijkstra with the C++ values
def ev(c, sc):
    return -nodes[c]["val"] if c in nodes and nodes[c]["exp"] else sc
cost = {}; free = {}
pq = []
for f, k, bonus in roots:  # a root starts at cost -bonus
    c0 = -bonus
    if f not in cost or c0 < cost[f] - 1e-9 or (abs(c0 - cost[f]) < 1e-9 and k > free[f]):
        free[f] = k if f not in cost or c0 < cost[f] - 1e-9 else max(free[f], k)
        cost[f] = c0
        heapq.heappush(pq, (c0, f))
done = set()
while pq:
    c0, f = heapq.heappop(pq)
    if f in done:
        continue
    done.add(f)
    n = nodes[f]
    if not n["exp"]:
        continue
    for c, sc in n["edges"]:
        step = 0.0 if free[f] > 0 else PLY + max(0, n["val"] - ev(c, sc)) / UNITS
        nc = c0 + step; nf = max(0, free[f] - 1)
        if c not in cost or nc < cost[c] - 1e-9 or (abs(nc - cost[c]) < 1e-9 and nf > free[c]):
            cost[c] = nc; free[c] = nf
            heapq.heappush(pq, (nc, f if False else c))
bad_cost = sum(1 for f, n in nodes.items() if abs(cost.get(f, float("inf")) - n["cost"]) > 1e-6)
exp = sum(n["exp"] for n in nodes.values())
print(f"nodes {len(nodes)}, expanded {exp}, value mismatches {bad_val}, cost mismatches {bad_cost}")
sys.exit(1 if bad_val or bad_cost else 0)
