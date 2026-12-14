#!/usr/bin/env python3
"""Capture positions for a from-to policy (the transformer research net): the 1B policy data has only quiet
positions, a pure policy player also has to choose between captures.

    capture_data.py generate OUT.raw GAMES WORKERS [--prob 0.05] [--book B] [--engine E]
        self-play with the 1B data's generation settings (nodes=1500, prob, cap=300, the same draw adjudication
        and 2-PV deviations as movegen generate) and keeps every sampled position where the side to move has
        >= 2 legal captures (engine --generate --sample_captures 1). Resumable: games are played in blocks of
        10,000, each block appended to OUT.raw (16 bytes per position: wp, bp, k, color as int32, engine
        bitboards); OUT.raw.done counts the finished blocks. Positions are deduplicated by "label".
    capture_data.py label OUT.raw OUT WORKERS [--val 250000] [--nodes 2500,2500,1500,750] [--engine E]
        dedups and shuffles the positions (fixed seed), then searches every legal capture with the rescoring
        budget (engine --eval-loop --children --children_ft --no_mlh) and writes OUT.train.cap1 and OUT.val.cap1
        (the first VAL positions). Resumable: chunks of 500,000 positions in OUT.chunks/.
    capture_data.py stats FILE.cap1
        counts, options per position, and how often "take the most material" is worse than the best capture.

CAP1 file: 16-byte header (magic "CAP1", version 1 as uint32, record count as uint64), then 64-byte records:
    uint32 wp, bp, k     the position from the mover's view (the mover's pieces in wp, as the policy loader's
                         bitboards: a position with Black to move is mirrored, squares s -> 31 - s)
    int16  root          root value (mover's view, searched without MLH like the value labels)
    uint8  n             legal captures stored (<= 8; positions with more are skipped and counted)
    uint8  pieces        pieces on the board
    8 x { uint8 from, uint8 to, uint8 taken (men + 16 * kings captured), uint8 0, int16 score }
                         from / to in the same frame (the policy's 32 x 32 from-to index is 32 * from + to);
                         score = value after the capture from the mover's view (children searched with MLH);
                         two capture paths with the same from and to (0.16 % of the positions) are merged
                         into one entry with the better score
"""
import argparse
import os
import random
import subprocess
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ENGINE = os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512")
BOOK = os.path.join(ROOT, "Training", "Positions", "tiny_plus4_noballot.book")
MAGIC, VERSION, HEADER = 0x31504143, 1, 16           # "CAP1"
MAXC = 8
REC = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("root", "<i2"), ("n", "u1"), ("pieces", "u1"),
                ("frm", "u1", MAXC), ("to", "u1", MAXC), ("taken", "u1", MAXC), ("pad", "u1", MAXC),
                ("score", "<i2", MAXC)])
# the record is written field by field in this order: wp bp k root n pieces, then per child from to taken pad score
GEN_ARGS = ("--generate --nodes 1500 --depth 128 --sample_cap 300 --sample_captures 1 "
            "--adj_draw_count 8 --adj_draw_score 5 --adj_draw_min_ply 5 --adj_draw_max_pieces 10 --adj_draw_prob 0.9 "
            "--multi-pv-prob 0.9 --multi-pv-eval-diff 65 --multi-pv-min-pieces 10").split()


def mirror(x):
    return int(f"{x:032b}"[::-1], 2)


def fen(wp, bp, k, color):
    """engine bitboards -> FEN (square index i = PDN square i + 1)"""
    def sq(bb):
        return ",".join(("K" if k >> i & 1 else "") + str(i + 1) for i in range(32) if bb >> i & 1)
    return ("B" if color == -1 else "W") + ":W" + sq(wp) + ":B" + sq(bp)


# ---------------------------------------------------------------- generate
def generate(a):
    book = [l.strip() for l in open(a.book).read().split("\n")[1:] if l.strip()]
    block = 10_000
    done_path = a.out + ".done"
    done = int(open(done_path).read()) if os.path.exists(done_path) else 0
    blocks = (a.games + block - 1) // block
    print(f"{len(book):,} openings; {a.games:,} games in {blocks} blocks of {block:,}, {done} done; prob {a.prob}",
          flush=True)
    for b in range(done, blocks):
        rng = random.Random(1_000_003 * b + 17)
        ops = [rng.choice(book) for _ in range(min(block, a.games - b * block))]
        found, lock = [], threading.Lock()

        def worker(wid, chunk):
            p = subprocess.Popen(["nice", "-n", str(a.nice), a.engine] + GEN_ARGS +
                                 ["--sample_prob", str(a.prob), "--seed", str(b * 1000 + wid)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1)
            mine = []
            for f in chunk:
                p.stdin.write(f + "\n"); p.stdin.flush()
                while p.stdout.readline().strip() != "BEGIN":
                    pass
                for line in p.stdout:
                    line = line.strip()
                    if line == "END":
                        break
                    t = line.split("!")
                    if t[4].startswith("CAPTURE") and int(t[4].split(":")[1]) >= 2:
                        mine.append((int(t[0]), int(t[1]), int(t[2]), int(t[3])))
            p.stdin.write("terminate\n"); p.stdin.flush(); p.wait()
            with lock:
                found.extend(mine)

        ts = [threading.Thread(target=worker, args=(w, ops[w::a.workers])) for w in range(a.workers)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        arr = np.array(found, dtype=np.int64).reshape(-1, 4).astype(np.uint32).view(np.int32)
        with open(a.out, "ab") as f:
            f.write(arr.tobytes())
        with open(done_path + ".tmp", "w") as f:
            f.write(str(b + 1))
        os.replace(done_path + ".tmp", done_path)
        total = os.path.getsize(a.out) // 16
        print(f"block {b + 1}/{blocks}: {len(found):,} positions (file {total:,})", flush=True)


# ---------------------------------------------------------------- label
def label_chunk(rows, engine, workers, nodes, nice):
    out = [None] * len(rows)

    def work(idx):
        p = subprocess.Popen(["nice", "-n", str(nice), engine, "--eval-loop", "--children", "--children_ft",
                              "--nodes_phase", nodes, "--no_mlh"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=1)
        if p.stdout.readline().strip() != "no_mlh":
            raise SystemExit("the engine did not confirm --no_mlh (too old?)")
        for i in idx:
            wp, bp, k, c = (int(v) for v in rows[i])
            p.stdin.write(fen(wp & 0xFFFFFFFF, bp & 0xFFFFFFFF, k & 0xFFFFFFFF, c) + "\n"); p.stdin.flush()
            out[i] = p.stdout.readline().split()
        p.stdin.write("terminate\n"); p.stdin.flush(); p.wait()

    ts = [threading.Thread(target=work, args=(list(range(w, len(rows), workers)),)) for w in range(workers)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    rec = np.zeros(len(rows), dtype=REC)
    keep = np.zeros(len(rows), dtype=bool)
    for i, (row, o) in enumerate(zip(rows, out)):
        wp, bp, k, c = (int(row[0]) & 0xFFFFFFFF, int(row[1]) & 0xFFFFFFFF, int(row[2]) & 0xFFFFFFFF,
                         int(row[3]))
        if c == -1:                                   # mover's view, as the policy loader
            wp, bp, k = mirror(bp), mirror(wp), mirror(k)
        root, n = int(o[0]), int(o[1])
        best = {}
        for j in range(n):
            f, t, caps, s = (int(v) for v in o[2 + 4 * j: 6 + 4 * j])
            taken = bin(caps & ~k).count("1") + 16 * bin(caps & k).count("1")
            if (f, t) not in best or s > best[(f, t)][1]:
                best[(f, t)] = (taken, s)
        if not (2 <= len(best) <= MAXC):
            continue
        r = rec[i]
        r["wp"], r["bp"], r["k"], r["root"] = wp, bp, k, max(-32768, min(32767, root))
        r["n"], r["pieces"] = len(best), bin(wp | bp).count("1")
        for j, ((f, t), (taken, s)) in enumerate(sorted(best.items())):
            r["frm"][j], r["to"][j], r["taken"][j], r["score"][j] = f, t, taken, max(-32768, min(32767, s))
        keep[i] = True
    return rec[keep], int((~keep).sum())


def write_cap1(path, rec):
    with open(path + ".tmp", "wb") as f:
        f.write(np.array([MAGIC, VERSION], dtype="<u4").tobytes() + np.array([len(rec)], dtype="<u8").tobytes())
        f.write(to_bytes(rec))
    os.replace(path + ".tmp", path)


def to_bytes(rec):
    """records in the on-disk child layout (from, to, taken, pad, score per child)"""
    n = len(rec)
    buf = np.zeros((n, 64), dtype=np.uint8)
    head = np.zeros(n, dtype=[("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("root", "<i2"), ("n", "u1"), ("pieces", "u1")])
    for f in head.dtype.names:
        head[f] = rec[f]
    buf[:, :16] = head.view(np.uint8).reshape(n, 16)
    ch = np.zeros((n, MAXC), dtype=[("frm", "u1"), ("to", "u1"), ("taken", "u1"), ("pad", "u1"), ("score", "<i2")])
    for f in ch.dtype.names:
        ch[f] = rec[f]
    buf[:, 16:] = ch.view(np.uint8).reshape(n, 48)
    return buf.tobytes()


# the record exactly as on disk (64 bytes): the file can be memory-mapped and read without copies
DISK = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("root", "<i2"), ("n", "u1"), ("pieces", "u1"),
                 ("c", [("frm", "u1"), ("to", "u1"), ("taken", "u1"), ("pad", "u1"), ("score", "<i2")], (MAXC,))])
assert DISK.itemsize == 64


def open_cap1(path):
    """-> read-only memory map of the records (dtype DISK; children in r["c"]["frm"] etc., [N, 8]); uses no RAM
    beyond the page cache, for files of any size"""
    head = np.fromfile(path, dtype="<u4", count=4)
    if head[0] != MAGIC or head[1] != VERSION:
        raise SystemExit(f"{path}: not a CAP1 file")
    return np.memmap(path, dtype=DISK, mode="r", offset=HEADER)


def to_rec(d):
    """DISK records (any slice of open_cap1) -> REC array in RAM"""
    rec = np.zeros(len(d), dtype=REC)
    for f in ("wp", "bp", "k", "root", "n", "pieces"):
        rec[f] = d[f]
    for f in ("frm", "to", "taken", "score"):
        rec[f] = d["c"][f]
    return rec


def read_cap1(path):
    """-> REC array of the whole file in RAM (small files: chunks, validation; large files: open_cap1)"""
    return to_rec(open_cap1(path))


def label(a):
    raw = np.fromfile(a.raw, dtype=np.int32).reshape(-1, 4)
    _, first = np.unique(raw, axis=0, return_index=True)
    pos = raw[np.sort(first)]
    np.random.default_rng(20261210).shuffle(pos)
    print(f"{len(raw):,} positions, {len(pos):,} unique; val {a.val:,}", flush=True)
    del raw
    cdir = a.out + ".chunks"
    os.makedirs(cdir, exist_ok=True)
    C = 500_000
    nch = (len(pos) + C - 1) // C
    skipped = 0
    for i in range(nch):
        p = os.path.join(cdir, f"{i:05d}.cap1")
        if os.path.exists(p):
            continue
        rec, sk = label_chunk(pos[i * C:(i + 1) * C], a.engine, a.workers, a.nodes, a.nice)
        skipped += sk
        write_cap1(p, rec)
        print(f"chunk {i + 1}/{nch}: {len(rec):,} positions ({sk} skipped)", flush=True)
    recs = np.concatenate([read_cap1(os.path.join(cdir, f"{i:05d}.cap1")) for i in range(nch)])
    write_cap1(a.out + ".val.cap1", recs[:a.val])
    write_cap1(a.out + ".train.cap1", recs[a.val:])
    print(f"wrote {a.out}.val.cap1 ({min(a.val, len(recs)):,}) and {a.out}.train.cap1 ({max(0, len(recs) - a.val):,})",
          flush=True)


# ---------------------------------------------------------------- stats
def stats(a):
    d = open_cap1(a.file)
    cnt = np.zeros(MAXC + 1, dtype=np.int64)
    eq_n = worse_n = 0
    regret_sum = 0.0
    for s in range(0, len(d), 2_000_000):          # blocks: bounded memory for any file size
        r = to_rec(d[s:s + 2_000_000])
        n = r["n"].astype(int)
        cnt += np.bincount(n, minlength=MAXC + 1)
        valid = np.arange(MAXC)[None, :] < n[:, None]
        sc = np.where(valid, r["score"].astype(float), -np.inf)
        best = sc.max(1)
        mat = np.where(valid, (r["taken"] & 15) * 1.0 + (r["taken"] >> 4) * 1.5, -1.0)
        greedy = mat == mat.max(1, keepdims=True)
        g = np.where(greedy & valid, sc, 0).sum(1) / (greedy & valid).sum(1)
        regret_sum += np.minimum(500, best - g).sum()
        worse_n += int((best - g > 20).sum())
        eq_n += int((np.where(valid, mat, -np.inf).max(1) == np.where(valid, mat, np.inf).min(1)).sum())
    N = len(d)
    print(f"{N:,} positions; captures per position: " +
          ", ".join(f"{k}: {int(cnt[k]):,}" for k in range(2, MAXC + 1) if cnt[k]))
    print(f"all captures take the same material: {eq_n / N:.1%}; 'most material' (random among those) worse than "
          f"the best by > 20: {worse_n / N:.1%}, mean regret {regret_sum / N:.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("out"); g.add_argument("games", type=int); g.add_argument("workers", type=int)
    g.add_argument("--prob", type=float, default=0.05)
    g.add_argument("--book", default=BOOK)
    g.add_argument("--engine", default=ENGINE)
    g.add_argument("--nice", type=int, default=10)
    lb = sub.add_parser("label")
    lb.add_argument("raw"); lb.add_argument("out"); lb.add_argument("workers", type=int)
    lb.add_argument("--val", type=int, default=250_000)
    lb.add_argument("--nodes", default="2500,2500,1500,750")
    lb.add_argument("--engine", default=ENGINE)
    lb.add_argument("--nice", type=int, default=10)
    st = sub.add_parser("stats")
    st.add_argument("file")
    a = ap.parse_args()
    {"generate": generate, "label": label, "stats": stats}[a.cmd](a)


if __name__ == "__main__":
    main()
