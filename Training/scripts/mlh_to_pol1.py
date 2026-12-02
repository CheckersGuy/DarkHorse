#!/usr/bin/env python3
"""Converts an old sample file (18-byte records with the mlh field) into a POL1 file for the
fast loader: the VALUE field of every record becomes the moves-left label (plies until the
game ended), every sample has an empty child list.

    ~/training/bin/python scripts/mlh_to_pol1.py IN.samples OUT.pol1.samples
"""
import struct
import sys

import numpy as np

src = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("c", "i1"), ("mlh", "<i2"), ("res", "i1"), ("val", "<i2")])
dst = np.dtype([("wp", "<u4"), ("bp", "<u4"), ("k", "<u4"), ("c", "i1"), ("mlh", "<i2"), ("res", "i1"), ("val", "<i2"), ("n", "u1")])
assert src.itemsize == 18 and dst.itemsize == 19
inp, out = sys.argv[1], sys.argv[2]
import os
count = os.path.getsize(inp) // 18
with open(inp, "rb") as f, open(out, "wb") as g:
    g.write(struct.pack("<IQ", 0x504F4C31, count))
    done = 0
    while done < count:
        a = np.fromfile(f, dtype=src, count=min(20_000_000, count - done))
        b = np.zeros(a.size, dtype=dst)
        for name in ("wp", "bp", "k", "c", "mlh", "res"):
            b[name] = a[name]
        b["val"] = a["mlh"]
        b.tofile(g)
        done += a.size
print(f"{count} samples -> {out}")
