#!/usr/bin/env python3
"""Bucket-sensitive bit-exactness check: copies a value-net checkpoint, gives every bucket of the
output layer a distinct bias (so any bucket mix-up between training and engine changes the
evaluation), exports it, and runs check_value_engine.py on it.

    ~/training/bin/python scripts/check_buckets.py CKPT ENGINE [--buckets ID] [--residual] [--res-buckets N] [--ft8]
"""
import argparse, os, shutil, subprocess, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import Experimental as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("engine")
ap.add_argument("--buckets", type=int, default=128)
ap.add_argument("--residual", action="store_true"); ap.add_argument("--res-buckets", type=int, default=None)
ap.add_argument("--res-depth", type=int, default=4)
ap.add_argument("--ft8", action="store_true")
a = ap.parse_args()
model = E.ValueNetwork(run_name="x", l1=2048, num_buckets=a.buckets, residual=a.residual, res_buckets=a.res_buckets, res_depth=a.res_depth)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(ck["state_dict"])
with torch.no_grad():
    nb = model.output.delta_bias.shape[0]
    model.output.delta_bias.copy_(torch.linspace(-0.5, 0.5, nb).view(nb, 1))   # +-0.5 = +-63 eval units
    # the first hidden layer always has the main buckets: distinct biases there too
    n1 = model.layer_one.delta_bias.shape[0]
    model.layer_one.delta_bias.add_(torch.linspace(-0.3, 0.3, n1).view(n1, 1))
d = tempfile.mkdtemp()
run = os.path.join(d, "bucketcheck")
os.makedirs(run + "_ckpt")
ck["state_dict"] = model.state_dict()
torch.save(ck, run + "_ckpt/epoch=0.ckpt")
model.ft8 = a.ft8
model.to("cuda")
model.save_quantized_bucket(run + "_0.quant")
cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "check_value_engine.py"), run + "_ckpt/epoch=0.ckpt", a.engine]
cmd += ["--buckets", str(a.buckets), "--res-depth", str(a.res_depth)] + (["--residual"] if a.residual else []) + (["--res-buckets", str(a.res_buckets)] if a.res_buckets else []) + (["--ft8"] if a.ft8 else [])
out = subprocess.run(cmd, capture_output=True, text=True)
print((out.stdout + out.stderr).strip().splitlines()[-1])
shutil.rmtree(d)
