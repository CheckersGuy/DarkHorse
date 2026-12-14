#!/usr/bin/env python3
"""int8 / fp8 inference study for a trained transformer (train_transformer.py checkpoint), without training:
the four big matrix products of every block (qkv, proj, ff1, ff2 = 92 % of the weights and ~84 % of the own
kernels' time) get quantised operands, simulated in PyTorch inside the real model; everything else (smolgen,
attention, layer norms, residual stream, heads) stays fp32. Each recipe is compared with the float net on the
same positions: against the float outputs (same top move, KL, logit and value differences) and against the
labels (regret, value loss, ... by train_transformer.py's own metric code, with paired differences).

    ~/training/bin/python scripts/tf_int8_study.py CKPT [--recipes FILE | --recipe NAME:k=v,k=v ...] [--out DIR]

A recipe is NAME:key=value,... ; a key may be limited to one kind of product with a prefix (ff2.a=u8):
  a      activation operand: s8 (signed codes -127..127), u8 (0..255, needs off=min), fp8 (E4M3), float
  w      weight operand: int8 (one step per output row), fp8 (E4M3, one scale per output row), float
  off    per-channel offset subtracted before coding (its product with the weights goes into the bias, exact):
         none, mean, min
  alpha  per-input-channel prescale s_j = amax_j^alpha / wmax_j^(1 - alpha) (SmoothQuant; activations are divided
         by s_j, weight columns multiplied by it); none = 1 for every channel
  rng    activation step: max (largest calibration value), pX (percentile, e.g. p99.99), mse (least squared
         error of the activations), omse (least squared error of the product's output)
  wclip  weight step per output row: max (largest weight / 127) or mse (searched, weighted by the activations'
         second moments)
  bc     1 = bias correction (per output channel, sequential in forward order: the mean output of the float
         net on the calibration positions is restored)
  sites  which products are quantised: qkv+proj+ff1+ff2 (default all)
The simulated int8 product is exact: integer codes times integer codes, summed, times step_row x step_act.
Calibration: the first positions of the training file plus capture positions; evaluation: new.val, the capture
validation set, the label-check positions (deep labels).
"""
import argparse
import csv
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import Experimental as E  # noqa: E402
import train_transformer as T  # noqa: E402
from export_transformer import load_model  # noqa: E402

KINDS = ("qkv", "proj", "ff1", "ff2")
DEFAULT = dict(a="s8", w="int8", off="none", alpha="none", rng="max", wclip="max", bc="0", sites="qkv+proj+ff1+ff2",
               frozen="0")


class StopForward(Exception):
    pass


def e4m3(x):
    """nearest FP8 E4M3 value: 4 exponent bits, 3 mantissa bits, largest 448, subnormals (step 2^-9) below 2^-6"""
    a = x.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0 ** -6))).clamp(-6, 8)
    quantum = torch.exp2(e - 3)
    return torch.sign(x) * (torch.round(a / quantum) * quantum).clamp_max(448.0)


class Site(nn.Module):
    """one of the four products of a block: the Linear layer with switchable operand quantisation"""

    def __init__(self, lin, kind, layer):
        super().__init__()
        self.lin, self.kind, self.layer = lin, kind, layer
        self.mode = "float"          # float | collect | quant
        self.q = None                # the fitted recipe (dict of tensors)
        self.rows, self.take = [], 0  # collect: sampled input rows
        self.st = None               # collect: per-channel statistics of the input
        self.tap = None              # [sum over rows of the output, rows] when set
        self.stop = False

    def forward(self, x):
        if self.mode == "collect":
            X = x.reshape(-1, x.shape[-1]).float()
            st = self.st
            if st is None:
                st = self.st = dict(min=X.amin(0), max=X.amax(0), sum=X.double().sum(0), sq=(X.double() ** 2).sum(0),
                                    n=0, m4=(X.double() ** 4).sum())
            else:
                st["min"], st["max"] = torch.minimum(st["min"], X.amin(0)), torch.maximum(st["max"], X.amax(0))
                st["sum"] += X.double().sum(0)
                st["sq"] += (X.double() ** 2).sum(0)
                st["m4"] += (X.double() ** 4).sum()
            st["n"] += X.shape[0]
            if self.take:
                self.rows.append(X[torch.randint(0, X.shape[0], (self.take,), device=X.device)].cpu())
        if self.mode == "quant" and self.q is not None:
            q = self.q
            a = (x.to(q["m"].dtype) - q["m"]) * q["r"]                  # r = 1 / (s * step) (int8), c / s (fp8), 1 / s (float)
            if q["act"] == "int":
                a = torch.clamp(torch.round(a), q["lo"], q["hi"])
            elif q["act"] == "fp8":
                a = e4m3(a)
            y = F.linear(a, q["W"]) * q["oscale"] + q["bias"]
        else:
            y = self.lin(x)
        if self.tap is not None:
            Y = y.reshape(-1, y.shape[-1])
            self.tap[0] += Y.double().sum(0)
            self.tap[1] += Y.shape[0]
        if self.stop:
            raise StopForward
        return y


def wrap(model):
    sites = []
    for i, b in enumerate(model.blocks):
        b.qkv = Site(b.qkv, "qkv", i)
        b.proj = Site(b.proj, "proj", i)
        b.ff[0] = Site(b.ff[0], "ff1", i)
        b.ff[2] = Site(b.ff[2], "ff2", i)
        sites += [b.qkv, b.proj, b.ff[0], b.ff[2]]      # forward order
    return sites


def site_spec(spec, kind):
    out = dict(DEFAULT)
    out.update({k: v for k, v in spec.items() if "." not in k})
    out.update({k.split(".", 1)[1]: v for k, v in spec.items() if k.startswith(kind + ".")})
    return out


def abs_quantile(X, pct):
    a = X.abs().flatten()
    if a.numel() > 4_000_000:
        a = a[torch.randint(0, a.numel(), (4_000_000,), device=a.device)]
    k = min(a.numel(), max(1, int(round(a.numel() * pct / 100.0))))
    return a.kthvalue(k).values


@torch.no_grad()
def fit(site, sp, dev):
    """the site's quantisation for one recipe, from its calibration statistics and sampled rows"""
    if site.kind not in sp["sites"].split("+") or (sp["a"] == "float" and sp["w"] == "float" and sp["alpha"] == "none"
                                                   and sp["off"] == "none"):
        site.q = None
        return
    W, b = site.lin.weight.float(), site.lin.bias.float()         # [out, in], [out]
    X, st = site.X.to(dev), site.st
    mean = (st["sum"] / st["n"]).float()
    m = {"none": torch.zeros_like(mean), "mean": mean, "min": st["min"]}[sp["off"]]
    amax = torch.maximum((st["max"] - m).abs(), (st["min"] - m).abs()).clamp_min(1e-6)   # per channel, all calibration rows
    if sp["alpha"] == "none":
        s = torch.ones_like(amax)
    else:
        al = float(sp["alpha"])
        s = amax ** al / W.abs().amax(0).clamp_min(1e-8) ** (1 - al)
        s = s / torch.exp(torch.log(s).mean())
    Xs, Ws = (X - m) / s, W * s
    target = Xs @ Ws.t()
    # weights
    if sp["w"] == "int8":
        base = Ws.abs().amax(1, keepdim=True).clamp_min(1e-12)
        step = base / 127
        if sp["wclip"] == "mse":
            e2 = (Xs ** 2).mean(0)
            best = torch.full_like(base, float("inf"))
            for f in torch.linspace(0.4, 1.0, 31):
                st_f = base * f / 127
                err = (((torch.clamp(torch.round(Ws / st_f), -127, 127) * st_f - Ws) ** 2) * e2).sum(1, keepdim=True)
                better = err < best
                best, step = torch.where(better, err, best), torch.where(better, st_f, step)
        Wq = torch.clamp(torch.round(Ws / step), -127, 127)
        wscale = step.view(-1)
    elif sp["w"] == "fp8":
        cw = 448.0 / Ws.abs().amax(1, keepdim=True).clamp_min(1e-12)
        Wq, wscale = e4m3(Ws * cw), (1.0 / cw).view(-1)
    else:
        Wq, wscale = Ws, torch.ones(W.shape[0], device=dev)
    Wd = Wq * wscale.view(-1, 1)
    # activations
    lo = hi = 0.0
    top = (amax / s).max()                                        # largest |prescaled value| in the calibration
    if sp["a"] in ("s8", "u8"):
        lo, hi = (-127.0, 127.0) if sp["a"] == "s8" else (0.0, 255.0)
        if sp["rng"] == "max":
            D = top / hi
        elif sp["rng"].startswith("p"):
            D = abs_quantile(Xs, float(sp["rng"][1:])) / hi
        else:
            best, D = None, None
            for f in torch.logspace(math.log10(0.02), 0.0, 48):
                d = top * f / hi
                a = torch.clamp(torch.round(Xs / d), lo, hi) * d
                err = ((a - Xs) ** 2).sum() if sp["rng"] == "mse" else ((a @ Wd.t() - target) ** 2).sum()
                if best is None or err < best:
                    best, D = err, d
        r, ascale, act = 1.0 / (s * D), D, "int"
    elif sp["a"] == "fp8":
        c = 448.0 / top
        if sp["rng"] not in ("max",):
            best = None
            for f in torch.logspace(0.0, math.log10(64.0), 25):   # the top value saturates at 448 for f > 1
                cc = 448.0 * f / top
                err = ((e4m3(Xs * cc) / cc @ Wd.t() - target) ** 2).sum()
                if best is None or err < best:
                    best, c = err, cc
        r, ascale, act = c / s, 1.0 / c, "fp8"
    else:
        r, ascale, act = 1.0 / s, 1.0, "float"
    site.q = dict(m=m, r=r, lo=lo, hi=hi, act=act, W=Wq, oscale=wscale * ascale, bias=b + W @ m,
                  D=float(ascale), clip=float((Xs.abs() > hi * ascale).float().mean()) if act == "int" else 0.0)


@torch.no_grad()
def fit_frozen(site, fq, dev):
    """the quantisation a net was trained with (train_transformer.py --int8-qat, checkpoint key int8_q): its fixed
    input offsets and scales, weight codes from the weights as they are"""
    if fq is None:
        site.q = None
        return
    W, b = site.lin.weight.float(), site.lin.bias.float()
    m, r, D = fq["m"].to(dev), fq["r"].to(dev), float(fq["D"])
    Ws = W * (1.0 / (fq["r"].float() * D)).to(dev)     # the prescale exactly as QatLinear.set_q computes it
    step = Ws.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    site.q = dict(m=m, r=r, lo=fq["lo"], hi=fq["hi"], act="int", W=torch.clamp(torch.round(Ws / step), -127, 127),
                  oscale=step.view(-1) * D, bias=b + W @ m, D=D, clip=0.0)


def run_tokens(model, toks, dev):
    for t in toks:
        try:
            model(t.to(dev).long())
        except StopForward:
            pass


@torch.no_grad()
def bias_correction(model, sites, toks, dev, float_means):
    """forward order: each quantised site's bias gets (mean float output - mean output of the net as quantised
    so far) per output channel, measured on the calibration positions"""
    for i, s in enumerate(sites):
        if s.q is None:
            continue
        s.tap, s.stop = [torch.zeros(s.lin.out_features, dtype=torch.float64, device=dev), 0], True
        run_tokens(model, toks, dev)
        mean_q = (s.tap[0] / s.tap[1]).float()
        s.tap, s.stop = None, False
        s.q["bias"] = s.q["bias"] + (float_means[i] - mean_q)


class Acc:
    def __init__(self):
        self.d = {}

    def add(self, key, t):
        if t.numel() == 0:
            return
        t = t.double()
        a = self.d.setdefault(key, [0.0, 0.0, 0, 0.0])
        a[0] += float(t.sum())
        a[1] += float((t * t).sum())
        a[2] += t.numel()
        a[3] = max(a[3], float(t.abs().max()))

    def mean(self, key):
        a = self.d.get(key)
        return a[0] / a[2] if a and a[2] else float("nan")

    def se2(self, key):       # two standard errors of the mean
        a = self.d.get(key)
        if not a or a[2] < 2:
            return float("nan")
        var = max(a[1] / a[2] - (a[0] / a[2]) ** 2, 0.0)
        return 2 * math.sqrt(var / a[2])

    def max(self, key):
        a = self.d.get(key)
        return a[3] if a else float("nan")


@torch.no_grad()
def eval_set(model, data, dev, ref=None):
    """metrics of the model on a set; ref = the float net's stored outputs (then also the comparison with it)"""
    acc = Acc()
    store = dict(logits=[], v=[], regret=[], se=[]) if ref is None else None
    for i, b in enumerate(data["batches"]):
        t, ev, pieces = b["t"].to(dev).long(), b["ev"].to(dev).float(), b["pieces"].to(dev)
        q, m = b["q"].to(dev), b["m"].to(dev)
        if data["enc"]:
            q, m = T.enc_to_ft(q, 0.0), T.enc_to_ft(m, False)
        pl, vl = model(t)
        pl, vl = pl.float(), vl.float()
        se = T.value_terms(vl, ev)
        acc.add("value loss", se)
        acc.add("value loss 9+", se[pieces >= 9])
        acc.add("value loss 10+", se[pieces >= 10])
        keep = m.sum(1) >= 2
        regret = None
        if keep.any():
            ce, regret = T.policy_terms(pl, q, m)
            acc.add("policy CE", ce)
            acc.add("regret", regret)
            acc.add("top1 tie10", (regret <= T.TIE_TOL).float())
            acc.add("blunder", (regret > T.BLUNDER).float())
        if ref is None:
            store["logits"].append(pl.cpu())
            store["v"].append(vl.cpu())
            store["se"].append(se.cpu())
            store["regret"].append(regret.cpu() if regret is not None else None)
            continue
        fl, fv = ref["logits"][i].to(dev), ref["v"][i].to(dev)
        acc.add("d win prob", torch.sigmoid(vl) - torch.sigmoid(fv))
        acc.add("abs d win prob", (torch.sigmoid(vl) - torch.sigmoid(fv)).abs())
        acc.add("abs d value logit", (vl - fv).abs())
        acc.add("d value loss", se - ref["se"][i].to(dev))
        if keep.any():
            mk = m[keep]
            lq, lf = pl[keep].masked_fill(~mk, E.NEG), fl[keep].masked_fill(~mk, E.NEG)
            acc.add("same top move", (lq.argmax(1) == lf.argmax(1)).float())
            lpq, lpf = F.log_softmax(lq, 1), F.log_softmax(lf, 1)
            acc.add("KL", (lpf.exp() * (lpf - lpq)).masked_fill(~mk, 0.0).sum(1))
            acc.add("abs d logit", (pl[keep] - fl[keep]).abs()[mk])
            acc.add("d regret", regret - ref["regret"][i].to(dev))
    return acc, store


def load_quiet(path, B, batches, dev):
    out = []
    loader = T.make_loader(path, B, 0, False, dev)
    for i, (ev, bk, x, q, m) in enumerate(loader):
        if i >= batches:
            break
        out.append(dict(t=T.tokens_from_inputs(x).to(torch.uint8).cpu(), ev=ev.view(-1).cpu(), q=q.cpu(), m=m.cpu(),
                        pieces=x.sum(1).to(torch.int16).cpu()))
    if hasattr(loader, "close"):
        loader.close()
    return dict(batches=out, enc=True)


def load_caps(path, B, batches, dev):
    out = []
    for i, (root, t, q, m, mat) in enumerate(T.CaptureBatches(path, B, False, dev)):
        if i >= batches:
            break
        out.append(dict(t=t.to(torch.uint8).cpu(), ev=root.view(-1).float().cpu(), q=q.cpu(), m=m.cpu(),
                        pieces=(t != 0).sum(1).to(torch.int16).cpu()))
    return dict(batches=out, enc=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    td = os.path.join(HERE, "../../TrainingData")
    ap.add_argument("--train", default=os.path.join(td, "train.children.samples"))
    ap.add_argument("--val", default=os.path.join(td, "new.val.children.samples"))
    ap.add_argument("--caps-train", default=os.path.join(td, "captures/cap.train.cap1"))
    ap.add_argument("--caps-val", default=os.path.join(td, "captures/cap.val.cap1"))
    ap.add_argument("--deep", default=os.path.join(td, "labelcheck/R_x20.val"), help="label-check positions, 50k labels")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--calib-batches", type=int, default=16, help="quiet calibration batches (+ 1 of captures)")
    ap.add_argument("--bc-batches", type=int, default=4)
    ap.add_argument("--val-batches", type=int, default=49)
    ap.add_argument("--caps-batches", type=int, default=25)
    ap.add_argument("--deep-batches", type=int, default=49)
    ap.add_argument("--rows", type=int, default=8192, help="sampled input rows per product for the fits")
    ap.add_argument("--recipe", action="append", default=[])
    ap.add_argument("--recipes", default="", help="file with one recipe per line (# comments)")
    ap.add_argument("--out", default="", help="folder for TAG.csv (every metric of every recipe)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--ref-checkpoint", default="", help="the float net of ANOTHER checkpoint as the reference of "
                    "every comparison (default: the checkpoint's own float net)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (--device cpu)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev, B = a.device, a.batch_size
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False       # exact fp32: the only difference is the quantisation
    torch.backends.cudnn.allow_tf32 = False
    recipes = list(a.recipe)
    if a.recipes:
        recipes += [ln.strip() for ln in open(a.recipes) if ln.strip() and not ln.startswith("#")]
    recipes = [(r.partition(":")[0], dict(kv.split("=") for kv in r.partition(":")[2].split(",") if kv)) for r in recipes]

    model, margs, ck = load_model(a.checkpoint)
    model = model.to(dev).float().eval()
    sites = wrap(model)
    frozen = {(q["kind"], q["layer"]): q for q in ck.get("int8_q") or []}
    print(f"net: {margs['layers']} x {margs['dim']}, step {ck.get('step')}; {len(sites)} products"
          + (f"; trained with int8 rounding ({len(frozen)} products, recipe key frozen=1 uses its scales)" if frozen
             else ""), flush=True)

    t0 = time.time()
    calib = [b["t"] for b in load_quiet(a.train, B, a.calib_batches, dev)["batches"]]
    calib += [b["t"] for b in load_caps(a.caps_train, B, 1, dev)["batches"]]
    sets = {"new.val": load_quiet(a.val, B, a.val_batches, dev), "captures": load_caps(a.caps_val, B, a.caps_batches, dev),
            "deep labels": load_quiet(a.deep, B, a.deep_batches, dev)}
    print(f"data: {len(calib)} calibration batches, " + ", ".join(f"{k} {len(v['batches']) * B:,}" for k, v in sets.items())
          + f" positions ({time.time() - t0:.0f} s)", flush=True)

    # calibration pass of the float net: statistics and sampled rows of every product's input
    t0 = time.time()
    with torch.no_grad():
        for s in sites:
            s.mode, s.take = "collect", -(-a.rows // len(calib))
        run_tokens(model, calib, dev)
        for s in sites:
            s.mode, s.take = "float", 0
            s.X = torch.cat(s.rows)[:a.rows]
            s.rows = []
        # the float net's mean outputs on the bias-correction batches
        for s in sites:
            s.tap = [torch.zeros(s.lin.out_features, dtype=torch.float64, device=dev), 0]
        run_tokens(model, calib[:a.bc_batches], dev)
        float_means = [(s.tap[0] / s.tap[1]).float() for s in sites]
        for s in sites:
            s.tap = None
    print(f"calibration pass: {time.time() - t0:.0f} s\n\ninputs of the products (per kind: mean over the layers [worst layer]):",
          flush=True)
    print(f"  {'':5s}{'rms':>9s}{'largest':>10s}{'largest / rms':>15s}{'kurtosis':>10s}{'channel max: largest / median':>31s}"
          f"{'minimum':>10s}")
    for kind in KINDS:
        rows = []
        for s in sites:
            if s.kind != kind:
                continue
            st = s.st
            n = st["n"] * s.lin.in_features
            rms = math.sqrt(float(st["sq"].sum()) / n)
            big = float(torch.maximum(st["max"].abs(), st["min"].abs()).max())
            cm = torch.maximum(st["max"].abs(), st["min"].abs())
            rows.append((rms, big, big / rms, float(st["m4"]) / n / rms ** 4, float(cm.max() / cm.median()), float(st["min"].min())))
        mean = [sum(r[i] for r in rows) / len(rows) for i in range(6)]
        worst = [max(r[i] for r in rows) for i in range(5)] + [min(r[5] for r in rows)]
        print(f"  {kind:5s}{mean[0]:9.3f}{mean[1]:10.1f}{mean[2]:8.1f} [{worst[2]:5.1f}]{mean[3]:10.1f}"
              f"{mean[4]:18.1f} [{worst[4]:6.1f}]{mean[5]:10.3f}", flush=True)

    # the float net on the evaluation sets
    t0 = time.time()
    ref, base = {}, {}
    ref_model = model
    if a.ref_checkpoint:
        ref_model = load_model(a.ref_checkpoint)[0].to(dev).float().eval()
    for name, data in sets.items():
        base[name], ref[name] = eval_set(ref_model, data, dev)
    if a.ref_checkpoint:
        del ref_model
        print(f"\nreference of all comparisons: the float net of {a.ref_checkpoint}")
    b = base
    print(f"\nfloat net ({time.time() - t0:.0f} s): new.val regret {b['new.val'].mean('regret'):.3f}, top1 "
          f"{100 * b['new.val'].mean('top1 tie10'):.2f} %, CE {b['new.val'].mean('policy CE'):.4f}, value loss "
          f"{b['new.val'].mean('value loss'):.6f} (9+ {b['new.val'].mean('value loss 9+'):.6f}); captures regret "
          f"{b['captures'].mean('regret'):.3f}, value loss {b['captures'].mean('value loss'):.6f}; deep labels value loss 10+ "
          f"{b['deep labels'].mean('value loss 10+'):.6f}\n", flush=True)

    head = (f"{'recipe':26s}{'same top':>9s}{'KL':>9s}{'|dlogit|':>9s}{'max':>7s}{'|dwin|':>8s}{'max':>7s}"
            f"{'regret':>8s}{'d regret':>16s}{'top1':>7s}{'value loss':>11s}{'d %':>14s}"
            f"{'cap same':>9s}{'cap d regret':>16s}{'cap d vloss %':>14s}{'deep 10+ d %':>14s}{'s':>5s}")
    print(head, flush=True)
    rows_out = []
    for name, spec in recipes:
        t0 = time.time()
        sps = {k: site_spec(spec, k) for k in KINDS}
        for s in sites:
            if sps[s.kind]["frozen"] == "1":
                if not frozen:
                    raise SystemExit("frozen=1: the checkpoint has no int8_q (not trained with --int8-qat)")
                fit_frozen(s, frozen.get((s.kind, s.layer)), dev)
            else:
                fit(s, sps[s.kind], dev)
            s.mode = "quant"
        if any(sp["bc"] == "1" for sp in sps.values()):
            bias_correction(model, sites, calib[:a.bc_batches], dev, float_means)
        res = {k: eval_set(model, d, dev, ref[k])[0] for k, d in sets.items()}
        for s in sites:
            s.mode = "float"
        v, c, d = res["new.val"], res["captures"], res["deep labels"]
        bv, bc_, bd = base["new.val"], base["captures"], base["deep labels"]

        def pct(r, b0, key, dkey):
            return 100 * r.mean(dkey) / b0.mean(key), 100 * r.se2(dkey) / b0.mean(key)
        dv, dc, dd = pct(v, bv, "value loss", "d value loss"), pct(c, bc_, "value loss", "d value loss"), \
            pct(d, bd, "value loss 10+", "d value loss")
        print(f"{name:26s}{100 * v.mean('same top move'):8.2f}%{v.mean('KL'):9.5f}{v.mean('abs d logit'):9.4f}"
              f"{v.max('abs d logit'):7.2f}{v.mean('abs d win prob'):8.5f}{v.max('abs d win prob'):7.3f}"
              f"{v.mean('regret'):8.3f}{v.mean('d regret'):+9.3f} +-{v.se2('d regret'):5.3f}{100 * v.mean('top1 tie10'):7.2f}"
              f"{v.mean('value loss'):11.6f}{dv[0]:+8.2f} +-{dv[1]:4.2f}"
              f"{100 * c.mean('same top move'):8.2f}%{c.mean('d regret'):+9.3f} +-{c.se2('d regret'):5.3f}"
              f"{dc[0]:+8.2f} +-{dc[1]:4.2f}{dd[0]:+8.2f} +-{dd[1]:4.2f}{time.time() - t0:5.0f}", flush=True)
        row = dict(recipe=name, spec=",".join(f"{k}={x}" for k, x in spec.items()))
        for sn, r in res.items():
            for key in r.d:
                row[f"{sn} | {key}"] = r.mean(key)
                if key.startswith("d "):
                    row[f"{sn} | {key} 2se"] = r.se2(key)
                if key.startswith("abs "):
                    row[f"{sn} | {key} max"] = r.max(key)
        row["clipped share (mean over products)"] = sum(s.q["clip"] for s in sites if s.q) / max(1, sum(1 for s in sites if s.q))
        rows_out.append(row)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        keys = []
        for r in rows_out:
            keys += [k for k in r if k not in keys]
        base_row = dict(recipe="float", spec="")
        for sn, r in base.items():
            for key in r.d:
                base_row[f"{sn} | {key}"] = r.mean(key)
        with open(os.path.join(a.out, a.tag + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerow({k: base_row.get(k, "") for k in keys})
            for r in rows_out:
                w.writerow(r)


if __name__ == "__main__":
    main()
