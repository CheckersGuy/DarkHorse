"""Moves-left (MLH) head on a frozen transformer trunk, trained on Ed Gilbert's DTW distances (Lc0 style: one head
added after training, the trunk and the other heads unchanged).

  train_mlh_head.py --net CKPT.pt --train A.dtw [B.dtw ...] --val V.dtw --run NAME
                    [--target plies|log] [--rank W] [--steps N] [--groups G] [--lr LR]

Data (.dtw, Checks/dtw_label.cpp): positions with <= 8 pieces that are won or lost, each with the positions after all
of its moves; a position's label = plies to the end of the game with best play (wins odd, losses even).

Variants (owner, 2026-12-16): --target plies (Huber on plies / 100) or log (Huber on log(1 + plies)); --rank W adds
a pairwise ordering loss over sibling positions (the positions after the moves of one position, same result for
the side to move there): for siblings with labels a < b the head should predict a < b; logistic on the difference of
the predictions converted to plies, scale 2 plies.

Head: as the flat value head (per square dim -> 32, the 32 x 32 values -> 128 -> 1); random start, or the value
head's weights with --init value. The trunk runs in bf16 without gradients.

Validation (every --eval-every steps and at the end):
  mae         mean absolute error in plies of all labelled positions, also by label band
  order       share of sibling pairs (labels differ) in the right order
  best        positions that are won with >= 2 winning moves: share where the head's choice (smallest predicted
              distance among the winning moves) is a fastest win; waste = plies lost by the choice per move
  by_material the same for the 10 most common materials (and 0302 = three kings against two) of the winner's side
              (own men, own kings, opponent men, opponent kings): [positions, head best, head waste, policy best,
              policy waste]
  references  the same choice by the policy (highest prior among the winning moves) and by the value head (best
              value after the move), i.e. what the policy player / a value-only choice would play
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import train_transformer as T              # noqa: E402
from export_transformer import load_model  # noqa: E402

PREC = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("color", "i1"), ("wld", "u1"), ("dtw", "<i2"),
                 ("n", "u1")])
CREC = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("color", "i1"), ("wld", "u1"), ("dtw", "<i2")])


def rev32(x):
    """bit i -> bit 31 - i (square s -> 33 - s)"""
    x = x.astype(np.uint32)
    x = ((x >> 1) & 0x55555555) | ((x & 0x55555555) << 1)
    x = ((x >> 2) & 0x33333333) | ((x & 0x33333333) << 2)
    x = ((x >> 4) & 0x0F0F0F0F) | ((x & 0x0F0F0F0F) << 4)
    x = ((x >> 8) & 0x00FF00FF) | ((x & 0x00FF00FF) << 8)
    return ((x >> 16) | (x << 16)).astype(np.uint32)


def mover_view(wp, bp, k, color):
    """absolute bitboards -> mover's view (own, opponent, kings) as in tf_probe.view"""
    black = color < 0
    own = np.where(black, rev32(bp), wp)
    opp = np.where(black, rev32(wp), bp)
    kk = np.where(black, rev32(k), k)
    return own.astype(np.int64), opp.astype(np.int64), kk.astype(np.int64)


def lowbit(x):
    x = x.astype(np.int64)
    out = np.full(x.shape, -1, np.int64)
    nz = x != 0
    out[nz] = np.log2((x[nz] & -x[nz]).astype(np.float64)).astype(np.int64)
    return out


def load_dtw(path):
    """-> dict of arrays: all positions (parents and children) in mover view with labels, and per parent its first
    child index and child count (children of parent i are rows start[i] .. start[i] + n[i] - 1)"""
    cache = path + ".npz"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        return dict(np.load(cache))
    raw = open(path, "rb").read()
    assert raw[:4] == b"DTW1", path
    count = int(np.frombuffer(raw, "<u8", 1, 4)[0])
    off = 12
    par_off = np.empty(count, np.int64)
    nch = np.empty(count, np.int64)
    for i in range(count):   # sequential: each parent is followed by its children
        par_off[i] = off
        n = raw[off + 16]
        nch[i] = n
        off += 17 + 16 * n
    assert off == len(raw), (off, len(raw))
    buf = np.frombuffer(raw, np.uint8)
    par = np.empty(count, PREC)
    par.view(np.uint8).reshape(count, 17)[:] = buf[par_off[:, None] + np.arange(17)]
    child_off = np.repeat(par_off + 17, nch) + 16 * (np.arange(nch.sum()) - np.repeat(np.cumsum(nch) - nch, nch))
    ch = np.empty(int(nch.sum()), CREC)
    ch.view(np.uint8).reshape(-1, 16)[:] = buf[child_off[:, None] + np.arange(16)]
    # positions: parents first, then children
    wp = np.concatenate([par["wp"], ch["wp"]])
    bp = np.concatenate([par["bp"], ch["bp"]])
    k = np.concatenate([par["k"], ch["k"]])
    color = np.concatenate([par["color"], ch["color"]])
    own, opp, kk = mover_view(wp, bp, k, color)
    start = count + np.cumsum(nch) - nch
    # the move's from / to square in the parent's mover view -> policy index (32 * from + to)
    pw, pb = np.repeat(par["wp"], nch), np.repeat(par["bp"], nch)
    pcol = np.repeat(par["color"], nch)
    mine_before = np.where(pcol < 0, pb, pw)
    mine_after = np.where(pcol < 0, ch["bp"], ch["wp"])
    frm_abs = lowbit(mine_before & ~mine_after)
    to_abs = lowbit(mine_after & ~mine_before)
    frm = np.where(pcol < 0, 31 - frm_abs, frm_abs)
    to = np.where(pcol < 0, 31 - to_abs, to_abs)
    ft = np.where((frm_abs >= 0) & (to_abs >= 0), 32 * frm + to, -1)
    d = dict(own=own, opp=opp, k=kk, dtw=np.concatenate([par["dtw"], ch["dtw"]]).astype(np.int64),
             wld=np.concatenate([par["wld"], ch["wld"]]).astype(np.int64), start=start, n=nch, ft=ft,
             parents=np.int64(count))
    np.savez(cache, **d)
    return d


def merge(ds):
    if len(ds) == 1:
        return ds[0]
    out, base = {}, 0
    keys = ["own", "opp", "k", "dtw", "wld"]
    # reorder: all parents first, then all children, keeping the start indices consistent
    P = sum(int(d["parents"]) for d in ds)
    for key in keys:
        out[key] = np.concatenate([d[key][:int(d["parents"])] for d in ds] + [d[key][int(d["parents"]):] for d in ds])
    starts, cbase = [], P
    for d in ds:
        p = int(d["parents"])
        starts.append(d["start"] - p + cbase)
        cbase += len(d["dtw"]) - p
    out.update(start=np.concatenate(starts), n=np.concatenate([d["n"] for d in ds]),
               ft=np.concatenate([d["ft"] for d in ds]), parents=np.int64(P))
    return out


class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Flatten(1), nn.Linear(32 * 32, 128), nn.GELU(),
                                 nn.Linear(128, 1))

    def forward(self, h):
        return self.net(h).view(-1)


def to_plies(r, target):
    return 100.0 * r if target == "plies" else torch.expm1(r.clamp(max=7.0))


def target_of(dtw, target):
    return dtw / 100.0 if target == "plies" else torch.log1p(dtw)


def batch_of(d, parents, dev):
    """rows of the parents and all their children, with group ids (parent i of the batch -> group i)"""
    st, n = d["start"][parents], d["n"][parents]
    ch = np.repeat(st, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    rows = np.concatenate([parents, ch])
    grp = np.concatenate([np.full(len(parents), -1), np.repeat(np.arange(len(parents)), n)])
    t = lambda a: torch.from_numpy(a).to(dev)   # noqa: E731
    tok = T.tokens_from_bitboards(t(d["own"][rows]), t(d["opp"][rows]), t(d["k"][rows]))
    return tok, t(d["dtw"][rows]), t(d["wld"][rows]), t(grp), t(np.concatenate([np.full(len(parents), -1),
                                                                                 d["ft"][ch - int(d["parents"])]])), len(parents)


def rank_loss(pp, dtw, wld, grp, scale=2.0):
    """pairwise logistic loss over siblings (same group, same result, labels differ)"""
    ok = (grp >= 0) & (dtw >= 0)
    idx = torch.nonzero(ok).view(-1)
    g, y, w, p = grp[idx], dtw[idx].float(), wld[idx], pp[idx]
    same = (g[:, None] == g[None, :]) & (w[:, None] == w[None, :]) & (y[:, None] < y[None, :])
    if not same.any():
        return pp.sum() * 0, 0
    i, j = torch.nonzero(same, as_tuple=True)
    return F.softplus(-(p[j] - p[i]) / scale).mean(), len(i)


def trunk_out(model, tok):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.trunk(tok)
        pol = model.policy(h)
        val = model.value(h)
    return h.float(), pol.float(), val.float()


def evaluate(model, head, d, dev, target, groups=256, limit=0):
    head.eval()
    P = int(d["parents"]) if not limit else min(limit, int(d["parents"]))
    bands = [0, 20, 40, 60, 80, 100, 140, 10 ** 6]
    abs_err = np.zeros(len(bands) - 1)
    cnt = np.zeros(len(bands) - 1)
    pairs = right = 0
    best = {"head": [0, 0, 0.0], "policy": [0, 0, 0.0], "value": [0, 0, 0.0]}   # positions, optimal, wasted plies
    pc = lambda x: np.array([bin(int(v)).count("1") for v in x])   # noqa: E731
    own, opp, kk = d["own"][:P], d["opp"][:P], d["k"][:P]
    # material of the won positions from the winner's side: men / kings own, men / kings opponent (e.g. 0302 =
    # three kings against two)
    mat = [f"{a}{b}{c}{e}" for a, b, c, e in zip(pc(own & ~kk), pc(own & kk), pc(opp & ~kk), pc(opp & kk))]
    by_mat = {}   # material -> [positions, head optimal, head waste, policy optimal, policy waste]
    with torch.no_grad():
        for s in range(0, P, groups):
            parents = np.arange(s, min(P, s + groups))
            tok, dtw, wld, grp, ft, np_ = batch_of(d, parents, dev)
            h, pol, val = trunk_out(model, tok)
            pp = to_plies(head(h), target)
            lab = dtw >= 0
            e = (pp - dtw.float()).abs()
            for b in range(len(bands) - 1):
                m = lab & (dtw >= bands[b]) & (dtw < bands[b + 1])
                abs_err[b] += float(e[m].sum())
                cnt[b] += int(m.sum())
            # sibling order and the choice among winning moves
            g = grp.cpu().numpy()
            y, w, p = dtw.cpu().numpy(), wld.cpu().numpy(), pp.cpu().numpy()
            v, f = val.cpu().numpy(), ft.cpu().numpy()
            polc = pol.cpu().numpy()
            pw = wld[:np_].cpu().numpy()
            order = np.argsort(g, kind="stable")
            gs = g[order]
            cuts = np.searchsorted(gs, np.arange(np_ + 1))
            for gi in range(np_):
                rows = order[cuts[gi]:cuts[gi + 1]]
                rows = rows[y[rows] >= 0]
                for res in (0, 1):
                    r = rows[w[rows] == res]
                    if len(r) >= 2:
                        yy, ppp = y[r], p[r]
                        dif = yy[:, None] < yy[None, :]
                        pairs += int(dif.sum())
                        right += int((dif & (ppp[:, None] < ppp[None, :])).sum())
                if pw[gi] != 0:
                    continue
                win = rows[w[rows] == 1]           # moves into lost positions for the opponent = winning moves
                if len(win) < 2:
                    continue
                opt = y[win].min()
                choice = {"head": win[np.argmin(p[win])], "value": win[np.argmin(v[win])]}
                fw = f[win]
                if (fw >= 0).all():
                    choice["policy"] = win[np.argmax(polc[gi][fw])]
                for key, c in choice.items():
                    best[key][0] += 1
                    best[key][1] += int(y[c] == opt)
                    best[key][2] += float(y[c] - opt)
                if "policy" in choice:
                    m = by_mat.setdefault(mat[s + gi], [0, 0, 0.0, 0, 0.0])
                    hc, pc_ = choice["head"], choice["policy"]
                    m[0] += 1
                    m[1] += int(y[hc] == opt)
                    m[2] += float(y[hc] - opt)
                    m[3] += int(y[pc_] == opt)
                    m[4] += float(y[pc_] - opt)
    head.train()
    res = {"mae": float(abs_err.sum() / max(1, cnt.sum())),
           "mae_bands": {f"{bands[b]}-{bands[b + 1] - 1 if bands[b + 1] < 10 ** 6 else ''}":
                         round(float(abs_err[b] / max(1, cnt[b])), 2) for b in range(len(bands) - 1)},
           "order": right / max(1, pairs), "pairs": pairs}
    for key, (n, o, wst) in best.items():
        res[f"best_{key}"] = o / max(1, n)
        res[f"waste_{key}"] = wst / max(1, n)
    res["best_positions"] = best["head"][0]
    top = sorted(by_mat.items(), key=lambda kv: -kv[1][0])[:10]
    if "0302" in by_mat and "0302" not in dict(top):
        top.append(("0302", by_mat["0302"]))
    # per material: positions, head: fastest-win share / plies lost per move, policy: the same
    res["by_material"] = {k: [v[0], round(v[1] / v[0], 3), round(v[2] / v[0], 2), round(v[3] / v[0], 3),
                              round(v[4] / v[0], 2)] for k, v in top}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "Networks/tf8x512_vs_1b_snap/step487535.pt"))
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", choices=["plies", "log"], default="plies")
    ap.add_argument("--rank", type=float, default=0.0, help="weight of the sibling ordering loss (0 = off)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--groups", type=int, default=128, help="parents per step (with all their children)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", choices=["random", "value"], default="random")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-limit", type=int, default=50000, help="validation parents (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Networks/mlh_head"))
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    model, margs, _ = load_model(a.net)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    head = Head(margs["dim"]).to(dev)
    if a.init == "value":
        head.net.load_state_dict({k: v.float() for k, v in model.val.state_dict().items()})
    tr = merge([load_dtw(p) for p in a.train])
    va = load_dtw(a.val)
    P = int(tr["parents"])
    print(f"run {a.run}: target {a.target}, rank {a.rank}, init {a.init}, {a.steps} steps x {a.groups} parents; "
          f"train {P:,} parents / {len(tr['dtw']):,} positions, val {int(va['parents']):,} parents", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, a.run + ".log"), "a")
    t0, perm, pos_ = time.time(), rng.permutation(P), 0
    delta = 0.1 if a.target == "plies" else 0.5
    run_loss = run_rank = 0.0
    for step in range(1, a.steps + 1):
        if pos_ + a.groups > P:
            perm, pos_ = rng.permutation(P), 0
        parents = perm[pos_:pos_ + a.groups]
        pos_ += a.groups
        tok, dtw, wld, grp, _, _ = batch_of(tr, parents, dev)
        h, _, _ = trunk_out(model, tok)
        r = head(h)
        lab = dtw >= 0
        loss = F.huber_loss(r[lab], target_of(dtw[lab].float(), a.target), delta=delta)
        total = loss
        if a.rank > 0:
            rl, _ = rank_loss(to_plies(r, a.target), dtw, wld, grp)
            total = total + a.rank * rl
            run_rank += float(rl.detach())
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        sched.step()
        run_loss += float(loss)
        if step % 200 == 0:
            print(f"step {step} loss {run_loss / 200:.5f}" + (f" rank {run_rank / 200:.4f}" if a.rank else "")
                  + f" {time.time() - t0:.0f} s", flush=True)
            run_loss = run_rank = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, head, va, dev, a.target, limit=a.eval_limit if step < a.steps else 0)
            res.update(step=step, run=a.run)
            print(json.dumps(res), flush=True)
            log.write(json.dumps(res) + "\n")
            log.flush()
            torch.save({"head": head.state_dict(), "args": vars(a), "step": step, "dim": margs["dim"]},
                       os.path.join(a.out, a.run + ".pt"))


if __name__ == "__main__":
    main()
