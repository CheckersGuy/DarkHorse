#!/usr/bin/env python3
"""Slim weights file for the MCTS engine's own back end: NAME.dht without the fp16 values of the four big
products of every block (q / k / v, projection, both feed-forward layers), which then exist only as the int8
operands of NAME.q8 (export_q8.py). The engine accepts such a file only together with its NAME.q8 and int8
products (--q8 1; the CheckerBoard DLL with DH_MCTS_INT8=ON); with them it computes exactly the same as with
the full file, because the int8 path never reads those fp16 values.

    python3 scripts/slim_dht.py NAME.dht OUT.dht

Header field 12 (the file's number format) gets + 256; everything else (biases, layer norms, smolgen, heads)
is copied unchanged; a new checksum at the end. Layout as TfWeights::load / export_transformer.write_dht.
"""
import struct
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_transformer import dht_checksum  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    head = list(struct.unpack("<16I", data[:64]))
    if head[0] != 0x46544844 or head[1] not in (1, 257):
        raise SystemExit(f"{src}: not a weights file of the engine")
    if head[12] >> 8:
        raise SystemExit(f"{src}: already slim")
    if struct.unpack("<Q", data[-8:])[0] != dht_checksum(data[:-8]):
        raise SystemExit(f"{src}: checksum mismatch")
    layers, d, heads, ff, hd, sc, sh, sg = head[2:10]
    vh, bins = head[10] & 0xFF, head[10] >> 8
    mix = (head[1] >> 8) & 1
    width = 2 if (head[12] & 0xFF) == 1 else 4
    f = ff * d if ff <= 16 else ff
    hg = heads * sg
    pos, out, dropped = 64, [data[:64]], 0

    def take(n, keep=True):
        nonlocal pos, dropped
        chunk = data[pos:pos + n * width]
        assert len(chunk) == n * width, "file shorter than its header says"
        pos += n * width
        if keep:
            out.append(chunk)
        else:
            dropped += n

    take(5 * d)
    take(32 * d)
    for _ in range(layers):
        take(d); take(d)                         # n1
        take(3 * d * d, False); take(3 * d)      # qkv
        take(d * d, False); take(d)              # proj
        take(d); take(d)                         # n2
        if mix:
            take(5 * d)                          # board mixing before the feed-forward layer (version + 256)
        take(f * d, False); take(f)              # ff1
        take(d * f, False); take(d)              # ff2
        if sc:
            take(sc * d); take(sh * 32 * sc); take(sh); take(sh); take(sh)
            take(hg * sh); take(hg); take(hg); take(hg)
    if sc:
        take(32 * 32 * sg)
    take(d); take(d)                             # final norm
    take(hd * d); take(hd); take(hd * d); take(hd)
    if vh == 2:
        take(32 * d); take(32); take(128 * 32 * 32); take(128)
        nb = bins or 1
        take(nb * 128); take(nb)
    if pos != len(data) - 8:
        raise SystemExit(f"{src}: layout does not match the header ({pos} of {len(data) - 8} bytes read)")
    head[12] += 256
    out[0] = struct.pack("<16I", *head)
    payload = b"".join(out)
    with open(dst, "wb") as g:
        g.write(payload)
        g.write(struct.pack("<Q", dht_checksum(payload)))
    print(f"{dst}: {len(payload) + 8:,} bytes (was {len(data):,}; {dropped / 1e6:.2f}M fp16 weights of the big "
          f"products left out, they are in NAME.q8)")


if __name__ == "__main__":
    main()
