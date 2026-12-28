"""Moves-left net trained on exact distances AND on the order of sibling moves.
Data: raw 19-byte records of mlh_gen (a position, then the positions after its moves) and old labels / 1.2 for 9 and 10
pieces (from the mixed training file). Loss = squared error (label / 300) + rank_weight * softplus of the wrong-order
margin (in units of --rank-temp plies) of two positions after moves of the same position with different distances.
Everything lies in GPU memory (about 1.2 GB)."""
import argparse, glob, math, time
import numpy as np, torch, torch.nn.functional as F
import Experimental, mlh_net
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--exact", default="../TrainingData/mlhdtw/exact.*"); A("--mixed", default="../TrainingData/mlhdtw/train.samples")
A("--l1", type=int, default=128); A("--run", required=True); A("--steps", type=int, default=60000); A("--pairs", type=int, default=8192)
A("--rank-weight", type=float, default=0.003); A("--rank-temp", type=float, default=4.0); A("--lr", type=float, default=7e-3)
a = ap.parse_args(); torch.set_float32_matmul_precision("high"); torch.manual_seed(1)
R = np.dtype([("w", "<u4"), ("b", "<u4"), ("k", "<u4"), ("c", "i1"), ("mlh", "<i2"), ("res", "u1"), ("v", "<i2"), ("n", "u1")])
pc = lambda r: np.bitwise_count(r["w"] | r["b"])

def rev(x):
    x = x.astype(np.uint32); r = np.zeros_like(x)
    for i in range(32): r |= ((x >> np.uint32(i)) & np.uint32(1)) << np.uint32(31 - i)
    return r

def gpu(r):
    """bitboards with the side to move as white [N, 3], as int32"""
    f = r["c"] == -1
    p = np.stack([np.where(f, rev(r["b"]), r["w"]), np.where(f, rev(r["w"]), r["b"]), np.where(f, rev(r["k"]), r["k"])], 1)
    return torch.from_numpy(p.astype(np.uint32).view(np.int32)).cuda()

P, V, GS, GN = [], [], [], []; off = 0
for f in sorted(glob.glob(a.exact)):
    r = np.fromfile(f, R); n = len(r); i = np.arange(n)
    # a record is a parent if it is not one quiet move away from the last parent: found by walking runs of equal colour
    par = np.zeros(n, bool); last = 0; par[0] = True
    c, w, b = r["c"], r["w"].astype(np.uint32), r["b"].astype(np.uint32)
    cur = np.zeros(n, np.int64)
    # iterate: propose the previous parent = the last record with the other colour, accept if the boards fit
    chg = np.r_[True, c[1:] != c[:-1]]; run = np.maximum.accumulate(np.where(chg, i, 0)); cand = np.maximum(run - 1, 0)
    d = np.bitwise_count(w ^ w[cand]) + np.bitwise_count(b ^ b[cand])
    mover_ok = np.where(c[cand] == 1, b == b[cand], w == w[cand])
    child = (run > 0) & (d == 2) & mover_ok
    good = child & ~((r["v"][cand] % 2 == 1) & (r["v"] % 2 == 1))          # won parent: only the winning moves
    good &= ~child[cand] | (cand == 0)                                      # the candidate itself must be a parent
    idx = np.flatnonzero(good); key = cand[idx]; s = np.r_[True, key[1:] != key[:-1]]; st = np.flatnonzero(s); ln = np.diff(np.r_[st, len(idx)])
    ch = r[idx]; k = ln >= 2; keep = np.repeat(k, ln); ch = ch[keep]; ln = ln[k]; st = np.r_[0, np.cumsum(ln)[:-1]]
    P.append(gpu(ch)); V.append(torch.from_numpy(ch["v"].astype(np.int16)).cuda())
    GS.append(torch.from_numpy(np.repeat(st, ln) + off).cuda()); GN.append(torch.from_numpy(np.repeat(ln, ln).astype(np.int32)).cuda()); off += len(ch)
P, V, GS, GN = map(torch.cat, (P, V, GS, GN))
m = np.fromfile(a.mixed, R, offset=12); mp, mv = gpu(m), torch.from_numpy(np.minimum(m["v"], 300).astype(np.int16)).cuda(); del m
print(f"{len(V):,} sibling positions, {len(mv):,} mixed positions, {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
net = mlh_net.MLHNet(run_name="Networks/" + a.run, l1=a.l1, num_buckets=128); net.cuda().train(); net.opt_name = "rangerlite"; net.base_lr = a.lr
net.total_steps = a.steps; net.schedule = "cosine"; net.warmup_frac = 0.01; net.use_compile = False
opts, scheds = net.configure_optimizers(); opt = opts[0]
half = a.pairs; B = 2 * half + half

def lr_at(s):
    w = a.steps * 0.01
    return a.lr * (s / w if s < w else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - w) / (a.steps - w))))

def fwd(pos):
    # the inputs of the engine; int64 without sign extension for the bit tests
    q = (pos.long() & 0xFFFFFFFF).reshape(-1); x = Experimental.expand_inputs(q, len(pos)); bk = Experimental.bucket_ids(q, len(pos), 128)
    return net._logit((torch.zeros(len(pos), 1, device="cuda"), bk.view(-1, 1), x))[0]

t0 = time.time(); acc = torch.zeros(4, device="cuda")
for s in range(1, a.steps + 1):
    i = torch.randint(len(V), (half,), device="cuda"); j = GS[i] + (torch.rand(half, device="cuda") * GN[i]).long(); q = torch.randint(len(mv), (half,), device="cuda")
    lab = torch.cat([V[i], V[j], mv[q]]).float().clamp(max=300); out = fwd(torch.cat([P[i], P[j], mp[q]]))
    mse = (out - lab / 300).pow(2).mean(); dl = lab[:half] - lab[half:2 * half]; dp = (out[:half] - out[half:2 * half]) * 300; w = (dl != 0).float()
    rank = (F.softplus(-dp * dl.sign() / a.rank_temp) * w).sum() / w.sum().clamp(min=1)
    for g in opt.param_groups: g["lr"] = lr_at(s)
    opt.zero_grad(set_to_none=True); (mse + a.rank_weight * rank).backward(); opt.step()
    if hasattr(net, "clip_weights"): net.clip_weights()
    with torch.no_grad(): acc += torch.stack([mse, rank, ((dp * dl > 0).float() * w).sum() / w.sum().clamp(min=1), (out[:2 * half] - lab[:2 * half] / 300).abs().mean() * 300])
    if s % 5000 == 0 or s == 500:
        z = (acc / (5000 if s % 5000 == 0 and s > 5000 else 500 if s == 500 else 4500)).tolist(); acc.zero_()
        print(f"step {s}/{a.steps} {s / (time.time() - t0):.0f} it/s  mse {z[0]:.6f}  order loss {z[1]:.4f}  right order {100 * z[2]:.1f} %  error {z[3]:.1f} plies", flush=True)
net.save_quantized_bucket(f"Networks/{a.run}.quant"); print("saved", f"Networks/{a.run}.quant")
