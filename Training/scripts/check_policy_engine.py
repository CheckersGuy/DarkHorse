#!/usr/bin/env python3
"""Bit-exactness check of a policy net between the training code (QAT forward pass) and the engine.

    ~/training/bin/python scripts/check_policy_engine.py CKPT ENGINE [--val POL1] [--n 4096]
        [--l1 1024] [--buckets 128] [--residual] [--res-buckets N] [--res-depth D] [--ft8] [--sensitive]

CKPT: Networks/<run>_ckpt/epoch=K.ckpt; its export Networks/<run>_<K>.quant is what the engine loads
(--sensitive: a copy with distinct per-bucket biases is exported and compared instead, so that any
bucket mix-up shows). Compares all 128 raw outputs (127 * model output) with
`ENGINE --policy_file Q --policy_dump F` on positions the loader returned (decoded from its inputs,
side to move = white, written to a temporary POL1 file without children).
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import Experimental as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("engine")
ap.add_argument("--val", default="/home/leaguerobin/DarkHorse/TrainingData/new.val.children.samples")
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--l1", type=int, default=1024)
ap.add_argument("--buckets", type=int, default=128)
ap.add_argument("--residual", action="store_true")
ap.add_argument("--res-buckets", type=int, default=None)
ap.add_argument("--res-depth", type=int, default=4)
ap.add_argument("--ft8", action="store_true")
ap.add_argument("--sensitive", action="store_true")
a = ap.parse_args()

m = re.match(r"(.*)_ckpt/epoch=(\d+)\.ckpt$", a.ckpt)
if not m:
    sys.exit("checkpoint path must be Networks/<run>_ckpt/epoch=K.ckpt")
quant = f"{m.group(1)}_{m.group(2)}.quant"

model = E.PolicyNetwork(run_name="x", l1=a.l1, num_buckets=a.buckets, residual=a.residual,
                        res_buckets=a.res_buckets, res_depth=a.res_depth)
model.ft8 = a.ft8
model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"])
tmpdir = tempfile.mkdtemp()
if a.sensitive:
    with torch.no_grad():
        nb = model.output.delta_bias.shape[0]
        model.output.delta_bias.add_(torch.linspace(-0.5, 0.5, nb).view(nb, 1))
        n1 = model.layer_one.delta_bias.shape[0]
        model.layer_one.delta_bias.add_(torch.linspace(-0.3, 0.3, n1).view(n1, 1))
    quant = os.path.join(tmpdir, "sensitive.quant")
    model.to("cuda")
    model.save_quantized_bucket(quant)
model = model.cuda().eval()

data = E.PolicyLitDataModule(train_data=a.val, val_data=a.val, kind="policy", batch_size=a.n, num_buckets=a.buckets)
batch = next(iter(data.val_dataloader()))
_, buckets, x = batch[:3]
blocks = tuple(batch[5:8]) if len(batch) >= 8 else E.bucket_blocks_gpu(buckets, model.num_buckets)
with torch.no_grad():
    ours = (model.forward(x, buckets, blocks) * 127.0).round().long().cpu()

X = x.detach().cpu().numpy() > 0.5
pol = os.path.join(tmpdir, "pos.pol1")
with open(pol, "wb") as f:
    f.write(struct.pack("<IQ", 0x504F4C31, len(X)))
    for row in X:
        wp = bp = k = 0
        for sq in range(4, 32):
            if row[sq - 4]: wp |= 1 << sq
        for sq in range(0, 28):
            if row[28 + sq]: bp |= 1 << sq
        for sq in range(32):
            if row[56 + sq]: wp |= 1 << sq; k |= 1 << sq
            if row[88 + sq]: bp |= 1 << sq; k |= 1 << sq
        f.write(struct.pack("<IIIbhbhB", wp, bp, k, 1, 0, 0, 0, 0))
out = subprocess.run([os.path.abspath(a.engine), "--policy_file", os.path.abspath(quant), "--policy_dump", pol],
                     capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(a.engine))).stdout
rows = [list(map(int, l.split())) for l in out.splitlines() if re.fullmatch(r"-?\d+( -?\d+){127}", l.strip())]
if len(rows) != len(ours):
    sys.exit(f"engine printed {len(rows)} rows, expected {len(ours)}")
eng = torch.tensor(rows)
bad = (eng != ours).any(dim=1)
print(f"{os.path.basename(quant)}: {len(rows)} positions x 128 outputs, {int(bad.sum())} positions with mismatches")
