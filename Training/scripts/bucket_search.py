#!/usr/bin/env python3
"""Greedy search for a better 128-bucket scheme of the value net (7 yes/no position features).

Proxy: the bucketed layers specialise per bucket on the first hidden layer's 32 outputs. So for a
candidate split, fit one linear model per bucket from those 32 values (the bucket-independent shared
part of the trained net's first hidden layer, clipped like the engine) to the label (sigmoid of the
value / 127, as in training), on one half of the positions, and measure the squared error on the
other half. Lower = the split lets the per-bucket layers fit better.

    ~/training/bin/python scripts/bucket_search.py CKPT [--positions 2000000] [--bits 7]

Candidate features are computed from the loader's 120 inputs (side to move = white, as the net
sees it): per square own/opponent man/king and occupancy, kings present, piece-count thresholds,
material sign. The current scheme (the loader's bucket index) is scored for comparison.

Result 2026-12-03 (scheme M: fewer pieces, material ahead, <= 10 pieces, opponent on 14/6/9/17; proxy
0.016902 vs 0.018187 for scheme B): in training 3-4 % WORSE than B, the proxy ignores the bucketed first
hidden layer (2048 -> 32 per bucket), where B's square-occupancy split matters. Scheme M was removed.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import Experimental as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--train", default="/home/leaguerobin/DarkHorse/TrainingData/new.val.children.samples")
ap.add_argument("--positions", type=int, default=2_000_000)
ap.add_argument("--bits", type=int, default=7)
ap.add_argument("--ridge", type=float, default=1e-3)
a = ap.parse_args()
dev = "cuda"

# ---- data: inputs, labels, current buckets
data = E.PolicyLitDataModule(train_data=a.train, val_data=a.train, kind="value", batch_size=8192)
X, Y, B = [], [], []
n = 0
for batch in data.val_dataloader():
    ev, bk, x = batch[:3]
    X.append(x.to(dev)); Y.append(ev.view(-1).float().to(dev)); B.append(bk.view(-1).to(dev))
    n += x.shape[0]
    if n >= a.positions:
        break
X = torch.cat(X)[: a.positions]; Y = torch.cat(Y)[: a.positions]; B = torch.cat(B)[: a.positions].long()
N = X.shape[0]
target = torch.sigmoid(Y.clamp(-500, 500) / 127.0)
print(f"{N} positions", flush=True)

# ---- features: the shared part of the first hidden layer (engine units, clipped 0..127, scaled to 0..1)
model = E.ValueNetwork(run_name="/tmp/bucket_search", l1=2048)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()}, strict=False)
model = model.to(dev).eval()
with torch.no_grad():
    W = torch.clamp(model.accu.weight, -1.0, 1.0) * 127.0
    bias = model.accu.bias * 127.0
    phi = []
    for i in range(0, N, 65536):
        acc = torch.round(W) @ X[i:i + 65536].T + torch.round(bias)[:, None]
        acc = torch.clamp(acc.T, 0, 127)
        h = torch.floor(acc[:, :2048] * acc[:, 2048:] / 128.0)
        lw = torch.clamp(model.layer_one.shared_weight, model.min_weight_hidden, model.max_weight_hidden) * 64.0
        y = (h @ torch.round(lw).T + torch.round(model.layer_one.shared_bias * 127 * 64)) / 64.0
        phi.append(torch.clamp(torch.floor(y), 0, 127) / 127.0)
    phi = torch.cat(phi)
F = torch.cat([phi, torch.ones(N, 1, device=dev)], dim=1)          # [N, 33]
D = F.shape[1]
half = torch.rand(N, device=dev, generator=torch.Generator(device=dev).manual_seed(1)) < 0.5


def score(groups, ng):
    """held-out squared error of per-group ridge regressions F -> target"""
    XtX = torch.zeros(ng, D, D, device=dev); Xty = torch.zeros(ng, D, device=dev)
    idx = torch.nonzero(half).squeeze(1)
    for i in range(0, idx.numel(), 400_000):
        j = idx[i:i + 400_000]; f = F[j]; g = groups[j]
        XtX.index_add_(0, g, f[:, :, None] * f[:, None, :])
        Xty.index_add_(0, g, f * target[j, None])
    coef = torch.linalg.solve(XtX + a.ridge * torch.eye(D, device=dev), Xty)   # [ng, D]
    t = ~half
    pred = (F[t] * coef[groups[t]]).sum(1)
    return float(((pred - target[t]) ** 2).mean())


# ---- candidate yes/no features (side to move = white)
wm, bm, wk, bk = X[:, 0:28], X[:, 28:56], X[:, 56:88], X[:, 88:120]
own_man = torch.zeros(N, 32, device=dev); own_man[:, 4:32] = wm
opp_man = torch.zeros(N, 32, device=dev); opp_man[:, 0:28] = bm
own_any, opp_any = own_man + wk, opp_man + bk
cands = {}
for s in range(32):
    for name, t in (("own_man", own_man), ("opp_man", opp_man), ("own_king", wk), ("opp_king", bk),
                    ("occupied", own_any + opp_any), ("own_any", own_any), ("opp_any", opp_any)):
        v = t[:, s] > 0.5
        frac = float(v.float().mean())
        if 0.02 < frac < 0.98:
            cands[f"{name}{s}"] = v
pieces = X.sum(1)
nown, nopp = (own_any).sum(1), (opp_any).sum(1)
for k in (6, 8, 10, 12, 14, 16, 18, 20):
    cands[f"pieces<={k}"] = pieces <= k
cands["own_kings"] = wk.sum(1) > 0
cands["opp_kings"] = bk.sum(1) > 0
cands["any_kings"] = (wk.sum(1) + bk.sum(1)) > 0
cands["material>0"] = (nown + 0.5 * wk.sum(1)) > (nopp + 0.5 * bk.sum(1))
cands["material<0"] = (nown + 0.5 * wk.sum(1)) < (nopp + 0.5 * bk.sum(1))
cands["more_pieces"] = nown > nopp
cands["fewer_pieces"] = nown < nopp
print(f"{len(cands)} candidate features", flush=True)

print(f"no buckets:              {score(torch.zeros(N, dtype=torch.long, device=dev), 1):.6f}")
print(f"current scheme ({int(B.max()) + 1} buckets): {score(B, 128):.6f}", flush=True)
groups = torch.zeros(N, dtype=torch.long, device=dev)
chosen = []
for step in range(a.bits):
    best = None
    for name, v in cands.items():
        if name in chosen:
            continue
        sc = score(groups * 2 + v.long(), 2 ** (step + 1))
        if best is None or sc < best[1]:
            best = (name, sc)
    chosen.append(best[0])
    groups = groups * 2 + cands[best[0]].long()
    print(f"bit {step + 1}: {best[0]:16s} -> {best[1]:.6f}", flush=True)
print("chosen:", chosen)
