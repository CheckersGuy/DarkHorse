#!/usr/bin/env python3
"""int8 operands for the MCTS engine's own CUDA back end: fits an int8 recipe of tf_int8_study.py to a checkpoint
(or takes the fixed scales of a net trained with --int8-qat, recipe key frozen=1) and writes NAME.q8 next to the
engine's NAME.dht:

    ~/training/bin/python scripts/export_q8.py CKPT OUT.q8 [--recipe k=v,...] [--check N]

The four big products of every block (qkv, proj, ff1, ff2) are stored as the engine computes them:
    code[j] = clamp(round((x[j] - m[j]) * r[j]), lo, hi)          (round half to even)
    y[o]    = (sum_j code[j] * W[o, j]) * oscale[o] + bias[o]     (W int8, the sum exact)
Everything else (embeddings, layer norms, smolgen, attention, heads) comes from NAME.dht.

File: 8 x uint32 (magic "DHQ8", version 1, layers, dim, ff, 4 products per layer, 0, 0), then per layer and
product (qkv, proj, ff1, ff2): uint32 inputs k, uint32 outputs n, int32 lo, int32 hi, float32 m[k], r[k],
oscale[n], bias[n], int8 W[n, k]; at the end a uint64 checksum (export_transformer.dht_checksum).
--check N also writes OUT.q8.check: N positions (uint8 tokens [N, 32]) with this script's own int8 results
(float32 [N, 1024] policy logits, float32 [N] value logits) for the engine's CPU reference (TfTest q8check).
"""
import argparse
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import tf_int8_study as S  # noqa: E402
from export_transformer import dht_checksum, load_model  # noqa: E402

Q8_MAGIC = 0x38514844  # "DHQ8"
BEST = "rng=omse,ff2.a=u8,ff2.off=min,alpha=0.8,qkv.off=mean,ff1.off=mean,proj.off=mean,bc=1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    td = os.path.join(HERE, "../../TrainingData")
    ap.add_argument("--recipe", default=BEST)
    ap.add_argument("--train", default=os.path.join(td, "train.children.samples"))
    ap.add_argument("--caps-train", default=os.path.join(td, "captures/cap.train.cap1"))
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--calib-batches", type=int, default=64)
    ap.add_argument("--bc-batches", type=int, default=16)
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--check", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev, B = a.device, a.batch_size
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = dict(kv.split("=") for kv in a.recipe.split(",") if kv)
    model, margs, ck = load_model(a.checkpoint)
    with torch.no_grad():       # the engine's weights are the fp16 values of NAME.dht: fit and check with those
        for prm in model.parameters():
            prm.copy_(prm.half().float())
    model = model.to(dev).float().eval()
    sites = S.wrap(model)
    frozen = {(q["kind"], q["layer"]): q for q in ck.get("int8_q") or []}
    calib = [b["t"] for b in S.load_quiet(a.train, B, a.calib_batches, dev)["batches"]]
    calib += [b["t"] for b in S.load_caps(a.caps_train, B, 1, dev)["batches"]]
    with torch.no_grad():
        for s in sites:
            s.mode, s.take = "collect", -(-a.rows // len(calib))
        S.run_tokens(model, calib, dev)
        for s in sites:
            s.mode, s.take = "float", 0
            s.X = torch.cat(s.rows)[:a.rows]
            s.rows = []
        for s in sites:
            s.tap = [torch.zeros(s.lin.out_features, dtype=torch.float64, device=dev), 0]
        S.run_tokens(model, calib[:a.bc_batches], dev)
        float_means = [(s.tap[0] / s.tap[1]).float() for s in sites]
        for s in sites:
            s.tap = None
        check = torch.cat(calib)[-a.check:].contiguous() if a.check else None    # incl. the capture positions
        if check is not None:
            fl, fv = model(check.to(dev).long())
        sps = {k: S.site_spec(spec, k) for k in S.KINDS}
        for s in sites:
            if sps[s.kind]["frozen"] == "1":
                if not frozen:
                    raise SystemExit("frozen=1: the checkpoint has no int8_q (not trained with --int8-qat)")
                S.fit_frozen(s, frozen.get((s.kind, s.layer)), dev)
            else:
                S.fit(s, sps[s.kind], dev)
            if s.q is None or s.q["act"] != "int" or sps[s.kind]["w"] != "int8":
                raise SystemExit(f"{s.kind}: the engine needs int8 codes and int8 weights at every product")
            s.mode = "quant"
        if any(sp["bc"] == "1" for sp in sps.values()):
            S.bias_correction(model, sites, calib[:a.bc_batches], dev, float_means)
        payload = struct.pack("<8I", Q8_MAGIC, 1, margs["layers"], margs["dim"], margs.get("ff_hidden", 0) or margs.get("ff", 4), 4, 0, 0)
        for s in sites:
            q = s.q
            n, k = q["W"].shape
            W = q["W"].round().to(torch.int8).cpu()
            assert float((W.float() - q["W"].cpu()).abs().max()) == 0.0 and int(W.abs().max()) <= 127
            assert (q["lo"], q["hi"]) in ((-127.0, 127.0), (0.0, 255.0))
            payload += struct.pack("<2I2i", k, n, int(q["lo"]), int(q["hi"]))
            for t in (q["m"], q["r"], q["oscale"], q["bias"]):
                payload += t.float().cpu().numpy().astype("<f4").tobytes()
            payload += W.numpy().tobytes()
        with open(a.out, "wb") as f:
            f.write(payload)
            f.write(struct.pack("<Q", dht_checksum(payload)))
        print(f"{a.out}: {len(payload) + 8:,} bytes, {len(sites)} products, recipe {a.recipe}")
        if check is not None:
            ql32, _ = model(check.to(dev).long())
            # the check values in double precision: int8 codes amplify the last bits of fp32 (a code that flips
            # is a whole step), so only an exact pass can be compared with the engine's reference
            model = model.double()
            for s in sites:
                s.q = {k: (v.double() if torch.is_tensor(v) else v) for k, v in s.q.items()}
            ql, qv = model(check.to(dev).long())
            print(f"int8 in fp32 against int8 in fp64 (rounding flips): largest logit difference "
                  f"{float((ql - ql32).abs().max()):.3f}, mean {float((ql - ql32).abs().mean()):.4f}")
            ql, qv = ql.float(), qv.float()
            same = (ql.argmax(1) == fl.argmax(1)).float().mean()
            print(f"check positions: {check.shape[0]}; int8 against float here: largest logit difference "
                  f"{float((ql - fl).abs().max()):.3f}, mean {float((ql - fl).abs().mean()):.4f}, same largest logit "
                  f"{100 * float(same):.1f} %, largest value-logit difference {float((qv - fv).abs().max()):.4f}")
            with open(a.out + ".check", "wb") as f:
                f.write(struct.pack("<2I", 0x43385144, check.shape[0]))
                f.write(check.to(torch.uint8).cpu().numpy().tobytes())
                f.write(ql.float().cpu().numpy().astype("<f4").tobytes())
                f.write(qv.float().view(-1).cpu().numpy().astype("<f4").tobytes())
                f.write(fl.float().cpu().numpy().astype("<f4").tobytes())
                f.write(fv.float().view(-1).cpu().numpy().astype("<f4").tobytes())


if __name__ == "__main__":
    main()
