#!/usr/bin/env python3
"""Evaluates moves-left (MLH) nets on a validation file: loads each .quant
(Network<128, 32, 32, 1, 128>, the engine's file format without a header) and computes the
engine's integer forward pass in numpy.

    ~/training/bin/python scripts/eval_mlh.py VAL.samples NET.quant [NET.quant ...]

Metrics against the label (plies until the game ended, clamped to 300): squared error on the
training scale (x/300), mean absolute error in plies, bias, and the error by label range.
"""
import sys

import numpy as np
import string_sum

L1, L2, L3, NB = 128, 32, 32, 128


def load(path):
    d = np.fromfile(path, dtype=np.uint8)
    o = 0
    def take(n, dt):
        nonlocal o
        a = d[o:o + n * np.dtype(dt).itemsize].view(dt).copy(); o += n * np.dtype(dt).itemsize
        return a
    ft_w = take(120 * 2 * L1, np.int16).reshape(120, 2 * L1)      # column-major export: [input][neuron]
    ft_b = take(2 * L1, np.int16)
    layers = []
    for n_in, n_out in ((L1, L2), (L2, L3), (L3, 1)):
        W = np.zeros((NB, n_out, n_in), np.int32); b = np.zeros((NB, n_out), np.int32)
        for k in range(NB):
            W[k] = take(n_out * n_in, np.int8).reshape(n_out, n_in)
            b[k] = take(n_out, np.int32)
        layers.append((W, b))
    assert o == len(d), (o, len(d))
    return ft_w.astype(np.int32), ft_b.astype(np.int32), layers


def forward(net, X, buckets):
    ft_w, ft_b, layers = net
    acc = X.astype(np.int32) @ ft_w + ft_b                 # int16 accumulator
    a = np.clip(acc, 0, 127)
    h = (a[:, :L1] * a[:, L1:]) >> 7                       # pairwise product
    for i, (W, b) in enumerate(layers):
        y = np.einsum("boi,bi->bo", W[buckets], h) + b[buckets]
        if i < 2:
            h = np.clip(y >> 6, 0, 127)
        else:
            out = np.trunc(y / 64.0)                       # output layer: sum / 64, truncated
    return out[:, 0] / 127.0                               # float units of the training (label / 300)


def main():
    val, nets = sys.argv[1], sys.argv[2:]
    B = 8192
    ld = string_sum.BatchProvider(val, 100000, B, False)
    n_batches = ld.num_samples // B
    Xs, Ms, Bs = [], [], []
    for _ in range(n_batches):
        res = np.zeros(B, np.float32); ev = np.zeros(B, np.float32); mv = np.zeros(B, np.int64); bk = np.zeros(B, np.int64)
        x = np.zeros(B * 120, np.float32); lm = np.zeros(B * 128, bool)
        ld.testing(x, lm, res, ev, mv, bk)
        Xs.append(x.reshape(B, 120).astype(np.int8)); Ms.append(mv.copy()); Bs.append(bk.copy())
    X = np.concatenate(Xs); M = np.clip(np.concatenate(Ms), 0, 300).astype(np.float64); BK = np.concatenate(Bs)
    print(f"{len(M)} validation positions, mean label {M.mean():.1f} plies")
    print(f"{'net':40s} {'loss(x1000)':>11s} {'MAE plies':>9s} {'bias':>6s}   MAE by label: <=30  31-80  81-150  >150")
    for path in nets:
        net = load(path)
        P = np.concatenate([forward(net, X[i:i + 65536], BK[i:i + 65536]) for i in range(0, len(M), 65536)]) * 300.0
        e = P - M
        bands = [np.abs(e[(M > lo) & (M <= hi)]).mean() for lo, hi in ((-1, 30), (30, 80), (80, 150), (150, 300))]
        print(f"{path.split('/')[-1]:40s} {1000 * np.mean((e / 300) ** 2):11.3f} {np.abs(e).mean():9.2f} {e.mean():+6.2f}   " + "  ".join(f"{b:5.1f}" for b in bands))


if __name__ == "__main__":
    main()
