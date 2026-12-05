#!/usr/bin/env python3
"""Bit-exactness check of a value net between the training code (QAT forward pass) and the engine.

    ~/training/bin/python scripts/check_value_engine.py CKPT ENGINE [--val POL1] [--n 8192]
        [--l1 2048] [--dual-act] [--residual] [--ft8]

CKPT: a lean-loop checkpoint (Networks/<run>_ckpt/epoch=K.ckpt); its .quant export must be the
file the engine loads: Networks/<run>_<K>.quant (derived from the checkpoint path).
ENGINE: an engine build for that architecture (e.g. cmake-build-debug/MainEngine-avx512).
Compares 127 * output of the model with `ENGINE --value_file Q --value_dump VAL --value_dump_n N`
on the first N samples of the validation file; prints the number of mismatches.
"""
import argparse
import os
import re
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import Experimental as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("engine")
ap.add_argument("--val", default="/home/leaguerobin/DarkHorse/TrainingData/new.val.children.samples")
ap.add_argument("--n", type=int, default=8192)
ap.add_argument("--l1", type=int, default=2048)
ap.add_argument("--dual-act", action="store_true")
ap.add_argument("--residual", action="store_true")
ap.add_argument("--buckets", type=int, default=128, help="bucket scheme ID of the net")
ap.add_argument("--res-buckets", type=int, default=None)
ap.add_argument("--res-depth", type=int, default=4)
ap.add_argument("--ft8", action="store_true")
a = ap.parse_args()

m = re.match(r"(.*)_ckpt/epoch=(\d+)\.ckpt$", a.ckpt)
if not m:
    sys.exit("checkpoint path must be Networks/<run>_ckpt/epoch=K.ckpt")
quant = f"{m.group(1)}_{m.group(2)}.quant"

model = E.ValueNetwork(run_name="/tmp/check_value_engine", l1=a.l1, num_buckets=a.buckets, dual_act=a.dual_act,
                       residual=a.residual, res_buckets=a.res_buckets, res_depth=a.res_depth)
model.ft8 = a.ft8
model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"])
model = model.cuda().eval()

data = E.PolicyLitDataModule(train_data=a.val, val_data=a.val, kind="value", batch_size=a.n, num_buckets=a.buckets)
batch = next(iter(data.val_dataloader()))
evals, buckets, x = batch[:3]
blocks = tuple(batch[3:6]) if len(batch) >= 6 else E.bucket_blocks_gpu(buckets, model.num_buckets)
with torch.no_grad():
    ours = (model.forward(x, buckets, blocks).view(-1) * 127.0).round().long().cpu().tolist()

# the loader does not keep the file order: write the positions it returned (decoded from the
# 120 input features, side to move = white as the loader presents them) to a small POL1 file
# and let the engine evaluate exactly those, in the same order
import struct, tempfile  # noqa: E402
X = x.detach().cpu().numpy() > 0.5
tmp = tempfile.NamedTemporaryFile(suffix=".pol1", delete=False)
tmp.write(struct.pack("<IQ", 0x504F4C31, len(X)))
for row in X:
    wp = bp = k = 0
    for sq in range(4, 32):
        if row[sq - 4]: wp |= 1 << sq
    for sq in range(0, 28):
        if row[28 + sq]: bp |= 1 << sq
    for sq in range(32):
        if row[56 + sq]: wp |= 1 << sq; k |= 1 << sq
        if row[88 + sq]: bp |= 1 << sq; k |= 1 << sq
    tmp.write(struct.pack("<IIIbhbhB", wp, bp, k, 1, 0, 0, 0, 0))
tmp.close()
out = subprocess.run([os.path.abspath(a.engine), "--value_file", os.path.abspath(quant), "--value_dump", tmp.name,
                      "--value_dump_n", str(a.n)], capture_output=True, text=True,
                     cwd=os.path.dirname(os.path.abspath(a.engine))).stdout.split()
os.unlink(tmp.name)
eng = [int(v) for v in out if re.fullmatch(r"-?\d+", v)][-a.n:]
if len(eng) != len(ours):
    sys.exit(f"engine printed {len(eng)} values, expected {len(ours)}")
bad = [(i, p, q) for i, (p, q) in enumerate(zip(ours, eng)) if p != q]
print(f"{quant}: {len(ours)} positions, {len(bad)} mismatches" + (f", first {bad[:5]}" if bad else ""))
