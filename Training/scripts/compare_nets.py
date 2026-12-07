#!/usr/bin/env python3
"""Where does a new value net improve on an old one? Evaluates both checkpoints (QAT forward pass =
the engine's arithmetic) on validation positions and breaks the squared error (sigmoid space, as the
training loss) down by game phase, kings, material, score size, a tactical proxy and capture threats.

    ~/training/bin/python scripts/compare_nets.py OLD_CKPT NEW_CKPT [--new-residual --new-res-buckets 8]
        [--n 2000000] [--examples 50]

Tactical proxy: |label - old net's static eval| > 100 (the search found something the old net missed).
Capture threat: the opponent would have a capture if it were its turn (engine move generator via
tools/threat_dump). Positions are as the net sees them (side to move = white). Writes the positions
with the largest improvement / deterioration as FENs to compare_nets_examples.txt.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import Experimental as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("old"); ap.add_argument("new")
ap.add_argument("--val", default="/home/leaguerobin/DarkHorse/TrainingData/new.val.children.samples")
ap.add_argument("--n", type=int, default=2_000_000)
ap.add_argument("--new-residual", action="store_true"); ap.add_argument("--new-res-buckets", type=int, default=None)
ap.add_argument("--old-residual", action="store_true"); ap.add_argument("--old-res-buckets", type=int, default=None)
# nets trained without --ft8 (16-bit input weights, e.g. the embedded value2048_1B40): load them as such
ap.add_argument("--old-ft16", action="store_true"); ap.add_argument("--new-ft16", action="store_true")
ap.add_argument("--examples", type=int, default=50)
a = ap.parse_args()
dev = "cuda"


def load(ckpt, residual, rb, ft16=False):
    m = E.ValueNetwork(run_name="x", l1=2048, residual=residual, res_buckets=rb)
    m.ft8 = not ft16
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    return m.to(dev).eval()


old = load(a.old, a.old_residual, a.old_res_buckets, a.old_ft16)
new = load(a.new, a.new_residual, a.new_res_buckets, a.new_ft16)
data = E.PolicyLitDataModule(train_data=a.val, val_data=a.val, kind="value", batch_size=8192)
X, EV, PO, PN = [], [], [], []
n = 0
with torch.no_grad():
    for batch in data.val_dataloader():
        ev, bk, x = batch[:3]
        blocks = tuple(batch[3:6]) if len(batch) >= 6 else E.bucket_blocks_gpu(bk, 128)
        PO.append((old.forward(x, bk, blocks).view(-1) * 127).cpu())
        PN.append((new.forward(x, bk, blocks).view(-1) * 127).cpu())
        X.append(x.cpu().to(torch.uint8)); EV.append(ev.view(-1).cpu())
        n += x.shape[0]
        if n >= a.n:
            break
X = torch.cat(X)[: a.n].numpy().astype(bool); ev = torch.cat(EV)[: a.n].numpy().astype(np.float64)
po = torch.cat(PO)[: a.n].numpy().astype(np.float64); pn = torch.cat(PN)[: a.n].numpy().astype(np.float64)
N = len(ev)
lab = np.clip(ev, -500, 500)
sig = lambda v: 1 / (1 + np.exp(-v / 127.0))
eo = (sig(po) - sig(lab)) ** 2
en = (sig(pn) - sig(lab)) ** 2

# bitboards of the positions (side to move = white), for features and FENs
wm, bm, wk, bk_ = X[:, 0:28], X[:, 28:56], X[:, 56:88], X[:, 88:120]
W = np.zeros(N, np.uint32); B = np.zeros(N, np.uint32); K = np.zeros(N, np.uint32)
for s in range(4, 32):
    W |= wm[:, s - 4].astype(np.uint32) << s
for s in range(28):
    B |= bm[:, s].astype(np.uint32) << s
for s in range(32):
    W |= wk[:, s].astype(np.uint32) << s; K |= wk[:, s].astype(np.uint32) << s
    B |= bk_[:, s].astype(np.uint32) << s; K |= bk_[:, s].astype(np.uint32) << s

# capture threats via the engine's move generator
tmp = tempfile.NamedTemporaryFile(suffix=".pol1", delete=False)
rec = np.zeros(N, dtype=np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("c", "i1"), ("m", "<i2"), ("r", "i1"), ("v", "<i2"), ("n", "u1")]))
rec["wp"], rec["bp"], rec["k"], rec["c"] = W, B, K, 1
tmp.write(struct.pack("<IQ", 0x504F4C31, N)); rec.tofile(tmp); tmp.close()
tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "threat_dump")
out = subprocess.run([tool, tmp.name], capture_output=True, text=True).stdout.split()
os.unlink(tmp.name)
tj = np.array(out, dtype=np.int8).reshape(-1, 2)
own_jump, threat = tj[:, 0].astype(bool), tj[:, 1].astype(bool)

pieces = X.sum(1)
nwk, nbk = wk.sum(1), bk_.sum(1)
mat = (wm.sum(1) + 1.5 * nwk) - (bm.sum(1) + 1.5 * nbk)
tact = np.abs(lab - po) > 100

def row(name, sel):
    c = int(sel.sum())
    if c < 1000:
        return
    o, nn = eo[sel].mean(), en[sel].mean()
    mo, mn = np.abs(po[sel] - lab[sel]).mean(), np.abs(pn[sel] - lab[sel]).mean()
    print(f"  {name:38s} {c:9d} {100*c/N:5.1f} %   loss {o:.6f} -> {nn:.6f} ({100*(nn/o-1):+5.1f} %)   MAE {mo:5.1f} -> {mn:5.1f}")

print(f"{N} positions; old loss {eo.mean():.6f}, new {en.mean():.6f} ({100*(en.mean()/eo.mean()-1):+.1f} %)")
print("game phase (pieces):")
for lo, hi in ((21, 24), (17, 20), (13, 16), (11, 12), (9, 10), (7, 8), (2, 6)):
    row(f"{lo}-{hi} pieces", (pieces >= lo) & (pieces <= hi))
print("kings:")
row("no kings", (nwk == 0) & (nbk == 0)); row("only own kings", (nwk > 0) & (nbk == 0))
row("only opponent kings", (nwk == 0) & (nbk > 0)); row("both have kings", (nwk > 0) & (nbk > 0))
print("material (side to move; men 1, kings 1.5):")
row("behind >= 1", mat <= -1); row("level (|diff| < 1)", np.abs(mat) < 1); row("ahead >= 1", mat >= 1)
print("behind by a man or more, split by the label (side to move's view):")
beh = mat <= -1
row("behind, label < -100 (really losing)", beh & (lab < -100))
row("behind, |label| <= 100 (compensated)", beh & (np.abs(lab) <= 100))
row("behind, label > 100 (winning anyway)", beh & (lab > 100))
row("behind, with a capture threat", beh & threat)
row("behind, no capture threat", beh & ~threat)
row("behind, <= 10 pieces", beh & (pieces <= 10))
row("behind, >= 11 pieces", beh & (pieces >= 11))
print("ahead by a man or more, split by the label:")
ahd = mat >= 1
row("ahead, label > 100 (really winning)", ahd & (lab > 100))
row("ahead, |label| <= 100 (compensated)", ahd & (np.abs(lab) <= 100))
row("ahead, label < -100 (losing anyway)", ahd & (lab < -100))
print("size of the label:")
for lo, hi in ((0, 25), (25, 100), (100, 300), (300, 499), (499, 501)):
    row(f"|label| {lo}-{hi}", (np.abs(lab) >= lo) & (np.abs(lab) < hi))
print("tactics:")
row("old net off by > 100 (search found more)", tact); row("old net within 100", ~tact)
row("capture threat (opponent could capture)", threat); row("no capture threat", ~threat)
row("threat and old net off by > 100", threat & tact)
if own_jump.any():
    row("side to move has a capture (should be 0)", own_jump)

# examples
def fen(i):
    sq = lambda bits: [str(s + 1) for s in range(32) if bits >> s & 1]
    w = ",".join(("K" if K[i] >> int(s) - 1 & 1 else "") + s for s in sq(int(W[i])))
    b = ",".join(("K" if K[i] >> int(s) - 1 & 1 else "") + s for s in sq(int(B[i])))
    return f"W:W{w}:B{b}"
gain = eo - en
with open("compare_nets_examples.txt", "w") as f:
    for title, idx in (("largest improvement", np.argsort(-gain)[: a.examples]), ("largest deterioration", np.argsort(gain)[: a.examples])):
        f.write(f"# {title}: label / old eval / new eval / threat / FEN (white to move)\n")
        for i in idx:
            f.write(f"{lab[i]:6.0f} {po[i]:6.0f} {pn[i]:6.0f} {int(threat[i])} {fen(i)}\n")
print("examples: compare_nets_examples.txt")
