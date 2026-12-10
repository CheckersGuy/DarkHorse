#!/usr/bin/env python3
"""Research net (never used in the engine): a transformer over the 32 dark squares with a policy head
and a value head, trained on the POL1 policy data (root value + scores of all children). Measures how
much of the label quality a large net can learn, compared with the embedded NNUE value and policy nets
evaluated on the same validation batches by the same metric code.

    ~/training/bin/python train_transformer.py --run tf8x256 [--layers 8 --dim 256 --heads 8]
        [--train /mnt/c/TrainingData/train.children.samples --positions 300000000 --epochs 1]
        [--val ../TrainingData/new.val.children.samples] [--resume]

Input: one token per square (empty / own man / own king / opponent man / opponent king), side to move
always "white" as in the data; learned square embeddings. Policy: 4 logits per square token = the
engine's move encoding 4 * from + direction (captures are not part of the data: quiet positions only).
Value: mean over the tokens -> MLP -> logit; loss as the NNUE value net (MSE of sigmoid(logit) against
sigmoid(value / 127)). Policy loss as train_policy.py: soft label softmax(q / 20), rows with >= 2 moves.
Log: exp_logs/<run>.log, checkpoint Networks/<run>_tf_ckpt/last.pt (every --eval-every steps).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Experimental as E  # noqa: E402
import string_sum  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VALUE_REF = os.path.join(HERE, "vast_sync/Networks/value4b_res8_lk01_3997.5M_ckpt/last.ckpt")   # embedded value net (SWA)
POLICY_REF = os.path.join(HERE, "vast_sync/Networks/policy_ft8_1B40_998.5M_ckpt/last.ckpt")     # embedded policy net (EMA)
EVAL_SCALE = 127.0
TEMPERATURE = 20.0
TIE_TOL = 10.0
BLUNDER = 50.0


def tokens_from_inputs(x):
    """the 120 NNUE inputs -> square states [B, 32] (0 empty, 1 own man, 2 own king, 3 opp man, 4 opp king)"""
    B = x.shape[0]
    t = torch.zeros(B, 32, dtype=torch.long, device=x.device)
    t[:, 4:32] += 1 * x[:, 0:28].long()      # white (mover) men on squares 4..31
    t[:, 0:28] += 3 * x[:, 28:56].long()     # black men on squares 0..27
    t += 2 * x[:, 56:88].long()              # white kings
    t += 4 * x[:, 88:120].long()             # black kings
    return t


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.heads = heads

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        h = h + self.proj(a)
        return h + self.ff(self.n2(h))


class CheckersTransformer(nn.Module):
    def __init__(self, layers=8, dim=256, heads=8, ff=4, value=True):
        super().__init__()
        self.tok = nn.Embedding(5, dim)
        self.sq = nn.Parameter(torch.randn(32, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, ff) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.pol = nn.Linear(dim, 4)
        self.val = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1)) if value else None

    def forward(self, t):
        h = self.tok(t) + self.sq
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        v = self.val(h.mean(1)).view(-1) if self.val is not None else None
        return self.pol(h).flatten(1), v   # [B, 128] (4 * sq + dir), [B] or None (--policy-only)


def policy_terms(logits, q, m):
    """soft-label CE (training loss) and the policy metrics of train_policy.py (rows with >= 2 moves)"""
    keep = m.sum(1) >= 2
    logits, q, m = logits[keep].float(), q[keep], m[keep]
    log_p = F.log_softmax(logits.masked_fill(~m, E.NEG), 1)
    target = torch.softmax(q.masked_fill(~m, E.NEG) / TEMPERATURE, 1)
    ce = -(target * log_p).sum(1)
    qm = q.clamp(-500, 500).masked_fill(~m, E.NEG)
    best = qm.max(1).values
    pred = logits.masked_fill(~m, E.NEG).argmax(1)
    regret = best - qm.gather(1, pred[:, None]).squeeze(1)
    return ce, regret


def value_terms(vlogit, ev):
    return (torch.sigmoid(vlogit.float()) - torch.sigmoid(ev.clamp(-500, 500) / EVAL_SCALE)).pow(2)


def load_refs(dev, value=True):
    """the embedded nets as QAT models (engine arithmetic): value 4B SWA, policy ft8 1B40 EMA"""
    refs = {}
    try:
        if not value:
            raise RuntimeError("policy-only run")
        ck = torch.load(VALUE_REF, map_location="cpu", weights_only=False)
        v = E.ValueNetwork(run_name="ref", l1=2048, num_buckets=128, residual=True, res_buckets=8)
        v.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            for p, a in zip(v.parameters(), ck["averages"]["swa"]):
                p.copy_(a)
        v.ft8 = True; v.qat = True
        refs["value"] = v.to(dev).eval()
    except Exception as e:   # noqa: BLE001
        print(f"no value reference: {e}", flush=True)
    try:
        ck = torch.load(POLICY_REF, map_location="cpu", weights_only=False)
        p_ = E.PolicyNetwork(run_name="ref", l1=1024, label_mode="soft", temperature=20.0, num_buckets=128)
        p_.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            for p, a in zip(p_.parameters(), ck["averages"]["ema"]):
                p.copy_(a)
        p_.ft8 = True; p_.qat = True
        refs["policy"] = p_.to(dev).eval()
    except Exception as e:   # noqa: BLE001
        print(f"no policy reference: {e}", flush=True)
    return refs


class CpuBatches:
    """synchronous loader for CPU runs (smoke tests): fill_compact + expand_compact"""

    def __init__(self, path, batch, limit, shuffle, one_pass):
        self.ds = E.PolicyBatchDataSet(batch, 1_000_000 if shuffle else 100_000, path, shuffle=shuffle,
                                       one_pass=one_pass, rotate=shuffle, limit=limit)
        self.B = batch

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        iter(self.ds)
        B, cap = self.B, self.B * 64
        slot = {"pos": torch.empty(B * 3, dtype=torch.int64), "evals": torch.empty(B), "buckets": torch.empty(B, dtype=torch.int64),
                "child_row": torch.empty(cap, dtype=torch.int64), "child_enc": torch.empty(cap, dtype=torch.int64),
                "child_score": torch.empty(cap)}
        while True:
            try:
                n = self.ds.fill_compact_into(slot)
            except StopIteration:
                return
            x, q, m = E.expand_compact(slot["pos"], slot["child_row"][:n], slot["child_enc"][:n], slot["child_score"][:n], B)
            yield slot["evals"].clone().view(B, 1), slot["buckets"].clone().view(B, 1), x, q, m


def make_loader(path, batch, limit, train, dev):
    if dev == "cpu":
        return CpuBatches(path, batch, limit, shuffle=train, one_pass=not train)
    ds = E.PolicyBatchDataSet(batch, 5_000_000 if train else 500_000, path, shuffle=train, one_pass=not train,
                              rotate=train, limit=limit)
    return E.ThreadedBatchLoader(ds, depth=4, device=dev, compact=True, kind="policy")


@torch.no_grad()
def evaluate(model, loader, dev, refs, max_batches=0, amp=True):
    """value loss (all / 9+ pieces), policy CE / regret / tie10 / blunder for the transformer and the references"""
    model.eval()
    acc = {}

    def add(name, key, t):
        s = acc.setdefault(name, {})
        a, n = s.get(key, (0.0, 0))
        s[key] = (a + float(t.double().sum()), n + t.numel())

    for i, (ev, bk, x, q, m) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        ev = ev.view(-1)
        nine, ten = x.sum(1) >= 9, x.sum(1) >= 10
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev != "cpu"):
            pl_, vl = model(tokens_from_inputs(x))
        outs = {"transformer": (pl_.float(), vl.float() if vl is not None else None)}
        if refs:
            blocks = E.bucket_blocks_gpu(bk, 128)
            outs["embedded NNUE"] = (refs["policy"].forward(x, bk, blocks).float() if "policy" in refs else None,
                                     refs["value"].forward(x, bk, blocks).view(-1).float() if "value" in refs else None)
        for name, (plog, vlog) in outs.items():
            if vlog is not None:
                se = value_terms(vlog, ev)
                add(name, "value loss", se)
                add(name, "value loss 9+", se[nine])
                add(name, "value loss 10+", se[ten])
            if plog is not None:
                ce, regret = policy_terms(plog, q, m)
                add(name, "policy CE", ce)
                add(name, "regret", regret)
                add(name, "top1 tie10", (regret <= TIE_TOL).float())
                add(name, "blunder", (regret > BLUNDER).float())
    model.train()
    return {name: {k: a / n for k, (a, n) in s.items() if n} for name, s in acc.items()}


def fmt(res):
    keys = ["value loss", "value loss 9+", "value loss 10+", "policy CE", "regret", "top1 tie10", "blunder"]
    lines = ["  " + f"{'':16s}" + "".join(f"{k:>15s}" for k in keys)]
    for name, s in res.items():
        lines.append("  " + f"{name:16s}" + "".join(f"{s[k]:15.6f}" if k in s else f"{'-':>15s}" for k in keys))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", default="/mnt/c/TrainingData/train.children.samples")
    ap.add_argument("--val", default=os.path.join(HERE, "../TrainingData/new.val.children.samples"))
    ap.add_argument("--positions", type=int, default=300_000_000, help="training positions per epoch (first N of the shuffled file)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--value-weight", type=float, default=50.0, help="value MSE (~0.008) x this + policy CE (~1.4)")
    ap.add_argument("--eval-every", type=int, default=10000, help="steps between validations / checkpoints")
    ap.add_argument("--eval-batches", type=int, default=0, help="validation batches per check (0 = whole set)")
    lc = os.path.join(HERE, "../TrainingData/labelcheck")
    ap.add_argument("--extra-val", nargs="*", default=[f"2.5k labels={lc}/B_x1.val", f"50k labels={lc}/R_x20.val"],
                    help="NAME=FILE value sets evaluated at every validation (label check: the same 1M positions "
                         "labelled with 2.5k nodes = the training labels' quality, and with 50k nodes = near truth)")
    ap.add_argument("--policy-only", action="store_true", help="no value head (policy loss and metrics only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-refs", action="store_true", help="skip the embedded-net comparison")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = True
    model = CheckersTransformer(a.layers, a.dim, a.heads, value=not a.policy_only).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "sq" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "sq" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev != "cpu")
    steps_per_epoch = a.positions // a.batch_size
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))

    ckdir = os.path.join(HERE, "Networks", f"{a.run}_tf_ckpt")
    os.makedirs(ckdir, exist_ok=True)
    step = 0
    if a.resume and os.path.exists(os.path.join(ckdir, "last.pt")):
        ck = torch.load(os.path.join(ckdir, "last.pt"), map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    print(f"run {a.run}: transformer {a.layers} x {a.dim} ({a.heads} heads), {nparams / 1e6:.2f}M parameters; "
          f"{a.positions:,} positions x {a.epochs} epochs = {total:,} steps of {a.batch_size}; lr {a.lr} cosine, "
          f"{'policy only' if a.policy_only else f'value weight {a.value_weight}'}; train {a.train}; val {a.val}", flush=True)

    fwd = model if (a.no_compile or dev == "cpu") else torch.compile(model)
    refs = {} if a.no_refs else load_refs(dev, value=not a.policy_only)
    train = make_loader(a.train, a.batch_size, a.positions, True, dev)
    vals = [("new.val", make_loader(a.val, a.batch_size, 0, False, dev))]
    for spec in ([] if a.policy_only else a.extra_val):
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            vals.append((name, make_loader(path, a.batch_size, 0, False, dev)))
    ref_done = set()
    t0, seen, run_pol, run_val = time.time(), 0, 0.0, 0.0

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)},
                   os.path.join(ckdir, "last.pt.tmp"))
        os.replace(os.path.join(ckdir, "last.pt.tmp"), os.path.join(ckdir, "last.pt"))

    def validate():
        # the references are evaluated once per set (their numbers do not change)
        for name, loader in vals:
            res = evaluate(model, loader, dev, refs if name not in ref_done else {}, a.eval_batches)
            ref_done.add(name)
            print(f"validation on {name} after step {step}:\n{fmt(res)}", flush=True)

    model.train()
    while step < total:
        for ev, bk, x, q, m in train:
            if step >= total:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
                pl_, vl = fwd(tokens_from_inputs(x))
            ce, _ = policy_terms(pl_, q, m)
            vloss = value_terms(vl, ev.view(-1)).mean() if vl is not None else torch.zeros((), device=x.device)
            loss = ce.mean() + a.value_weight * vloss if vl is not None else ce.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            seen += x.shape[0]
            run_pol += float(ce.mean().detach()) if step % 100 == 0 else 0.0
            run_val += float(vloss.detach()) if step % 100 == 0 else 0.0
            if step % 2000 == 0:
                dt = time.time() - t0
                print(f"step {step}/{total}  {seen / dt:,.0f} pos/s  lr {lr_at(step):.2e}  policy CE {run_pol / 20:.4f}  "
                      f"value loss {run_val / 20:.6f}  (eta {(total - step) * a.batch_size / max(seen / dt, 1) / 3600:.1f} h)",
                      flush=True)
                run_pol = run_val = 0.0
            if step % a.eval_every == 0 or step == total:
                save()
                validate()
    save()
    print("done", flush=True)
    if hasattr(train, "close"):
        train.close()


if __name__ == "__main__":
    main()
