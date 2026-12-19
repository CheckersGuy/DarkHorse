#!/usr/bin/env python3
"""band_eval.py NET.pt VAL.pol1 [--device cuda] [--batch 2048]

Policy and value accuracy of a transformer checkpoint per piece band against the labels of a POL1 file (e.g. the
relabelling run's validation set, today's 2.5k labels): positions, share, regret, top-1 (tie 10), blunder (> 50),
value loss (squared error of the win probabilities, labels clamped to +-500, as in train_transformer.py).
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

BANDS = [(2, 8), (9, 12), (13, 16), (17, 18), (19, 20), (21, 24)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    import train_transformer as T
    from export_transformer import load_model
    model, _, _ = load_model(a.net)
    model = model.to(a.device)
    loader = T.make_loader(a.val, a.batch, 0, False, a.device)
    acc = {b: [0, 0, 0.0, 0.0, 0.0, 0.0, 0] for b in BANDS}   # rows, policy rows, regret, top1, blunder, value se, value rows
    with torch.no_grad():
        for ev, bk, x, q, m in loader:
            ev = ev.view(-1)
            pieces = x.sum(1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device != "cpu"):
                pl_, vl = model(T.tokens_from_inputs(x))
            if model.head == "ft":
                q, m = T.enc_to_ft(q, 0.0), T.enc_to_ft(m, False)
            keep = m.sum(1) >= 2
            _, regret = T.policy_terms(pl_.float(), q, m)
            se = T.value_terms(vl.float(), ev) if vl is not None else None
            pk = pieces[keep]
            for b in BANDS:
                sel = (pieces >= b[0]) & (pieces <= b[1])
                ps = (pk >= b[0]) & (pk <= b[1])
                r = regret[ps]
                s = acc[b]
                s[0] += int(sel.sum()); s[1] += r.numel()
                s[2] += float(r.double().sum()); s[3] += float((r <= T.TIE_TOL).double().sum())
                s[4] += float((r > T.BLUNDER).double().sum())
                if se is not None:
                    s[5] += float(se[sel].double().sum()); s[6] += int(sel.sum())
    total = sum(s[0] for s in acc.values())
    print(f"{a.net} on {a.val}: {total:,} positions")
    print(f"{'pieces':>8} {'positions':>11} {'share':>7} {'regret':>8} {'top1':>7} {'blunder':>8} {'value loss':>11}")
    for b, s in acc.items():
        if not s[0]:
            continue
        pr = (s[2] / s[1], s[3] / s[1], s[4] / s[1]) if s[1] else (float("nan"),) * 3
        vl = s[5] / s[6] if s[6] else float("nan")
        print(f"{b[0]:>3}-{b[1]:<4} {s[0]:>11,} {100 * s[0] / total:>6.2f}% {pr[0]:>8.2f} {pr[1]:>7.4f} {pr[2]:>8.4f} {vl:>11.6f}")


if __name__ == "__main__":
    main()
