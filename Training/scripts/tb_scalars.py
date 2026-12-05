#!/usr/bin/env python3
"""Per-epoch validation scalars of training runs from their TensorBoard event files.
Run with the training venv (needs tensorboard):

    ~/training/bin/python tb_scalars.py RUN_DIR...          -> {run: [[epoch, loss, mae_cp, sign_acc, value_acc, value_regret, bias], ...]}
    ~/training/bin/python tb_scalars.py --all RUN_DIR       -> {run: {"val/x": [[epoch, value], ...], ...}}

one point per validation pass = per epoch (versions of a resumed run are merged by step).
"""
import glob
import json
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def series(d):
    """{tag: {step: value}} of all val/ scalars of one run directory (also val_ema/, val_swa/:
    the averaged weights of --avg runs)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "events.*"), recursive=True)):
        try:
            ea = EventAccumulator(f, size_guidance={"scalars": 0})
            ea.Reload()
            for t in ea.Tags()["scalars"]:
                if t.startswith(("val/", "val_ema/", "val_swa/")):
                    out.setdefault(t, {}).update({e.step: e.value for e in ea.Scalars(t)})
        except Exception:
            continue
    return out


args = sys.argv[1:]
full = args and args[0] == "--all"
if full:
    args = args[1:]
res = {}
for d in args:
    s = series(d)
    name = os.path.basename(d.rstrip("/"))
    if full:
        # epoch of a step = its position among the val/loss steps (SWA only exists in later epochs)
        epoch_of = {st: i for i, st in enumerate(sorted(s.get("val/loss", {})))}
        res[name] = {t: [[epoch_of.get(st, i), v] for i, (st, v) in enumerate(sorted(pts.items()))]
                     for t, pts in s.items()}
    else:
        loss = s.get("val/loss", {})
        extra = [s.get(t, {}) for t in ("val/mae_cp", "val/sign_acc", "val/value_acc", "val/value_regret", "val/bias")]
        res[name] = [[i, v] + [e.get(st) for e in extra] for i, (st, v) in enumerate(sorted(loss.items()))]
print(json.dumps(res))
