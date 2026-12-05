#!/usr/bin/env python3
"""Per-epoch comparison of a policy training run with the embedded policy net (same validation
set new.val; the embedded net's metrics come from the engine's --policy_eval, net_eval_cache.json).

    ~/training/bin/python scripts/policy_vs_embedded.py RUN_FULL     (e.g. policy_res8_1B_998.5M)
"""
import json, os, subprocess, sys
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
run = sys.argv[1]
d = json.loads(subprocess.run([sys.executable, os.path.join(T, "scripts", "tb_scalars.py"), "--all",
                               os.path.join(T, "lightning_logs", run)], capture_output=True, text=True).stdout)
t = list(d.values())[0]
emb = next(v["metrics"] for k, v in json.load(open(os.path.join(T, "net_eval_cache.json"))).items()
           if k.endswith("policy_500M_40ep.quant"))
cols = [("regret", "val/regret_mean", "val_ema/regret_mean", "val_swa/regret_mean", emb["regret"], "low", 2),
        ("top-1 (tie 10)", "val/top1_tie_aware", "val_ema/top1_tie_aware", "val_swa/top1_tie_aware", emb["top1_tie10"], "high", 4),
        ("blunder rate", "val/blunder_rate", "val_ema/blunder_rate", "val_swa/blunder_rate", emb["blunder50"], "low", 4)]
# only metrics that depend on the top-scored move: the engine's evaluation of the embedded net applies
# POLICY_SCALE before the softmax, the training's validation does not (CE, confidence, entropy differ)
ep = len(t.get("val/regret_mean", []))
print(f"{run}, after epoch {ep}; embedded policy net in the last column")
print(f"{'':16s} {'normal':>9s} {'EMA':>9s} {'SWA':>9s} {'embedded':>9s}   best vs embedded")
for name, a, e, s, ref, better, dg in cols:
    g = lambda k: t[k][-1][1] if k and k in t else None
    vals = [g(a), g(e), g(s)]
    f = lambda v: f"{v:9.{dg}f}" if v is not None else f"{'-':>9s}"
    cmp = ""
    if better and any(v is not None for v in vals):
        best = (min if better == "low" else max)(v for v in vals if v is not None)
        cmp = f"{100 * (best / ref - 1):+.1f} %" if better == "low" else f"{100 * (best - ref):+.2f} points"
    print(f"{name:16s} {f(vals[0])} {f(vals[1])} {f(vals[2])} {ref:9.{dg}f}   {cmp}")
