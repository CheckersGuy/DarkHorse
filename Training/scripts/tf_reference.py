#!/usr/bin/env python3
"""Reference outputs of a transformer checkpoint for the engine's own CUDA back end (TfTest, Checkers/CheckerEngineMCTS):

    python3 Training/scripts/tf_reference.py Networks/RUN_tf_ckpt/last.pt OUT.ref [N=256] [VAL.samples]

takes the first N positions of the validation file and writes OUT.ref:
    uint32 magic "DHTR", uint32 N, uint32 outputs (1024), uint32 0
    N x 32 uint8      square tokens (mover's view, as the engine's position_tokens)
    N x 1024 float32  outputs of the model with its weights rounded to fp16 (what OUT.dht holds), fp32 arithmetic
    N x 1024 float32  outputs of the training model (fp32 weights)
both in the exported layout (export_transformer.py: 1024 from-to logits, the value logit in output 12).
"""
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    import export_transformer as X
    import train_transformer as T
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    val = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "../../TrainingData/new.val.children.samples")
    m, a, ck = X.load_model(sys.argv[1])
    for _, _, x, _, _ in T.CpuBatches(val, n, 0, shuffle=False, one_pass=True):
        tokens = T.tokens_from_inputs(x)
        break
    torch.set_num_threads(8)
    with torch.no_grad():
        exact = X.reference(m, tokens)
        rounded = X.reference(X.round_fp16(m), tokens)
    with open(sys.argv[2], "wb") as f:
        f.write(struct.pack("<4I", 0x52544844, n, 1024, 0))
        f.write(tokens.to(torch.uint8).numpy().tobytes())
        f.write(rounded.float().numpy().astype("<f4").tobytes())
        f.write(exact.float().numpy().astype("<f4").tobytes())
    d = (rounded - exact).abs()
    print(f"{n} positions, step {ck.get('step')}: wrote {sys.argv[2]}; fp16 weights vs fp32 weights: max |difference| "
          f"{float(d.max()):.4f}, mean {float(d.mean()):.5f}; pieces per position {float((tokens > 0).sum(1).float().mean()):.1f}")


if __name__ == "__main__":
    main()
