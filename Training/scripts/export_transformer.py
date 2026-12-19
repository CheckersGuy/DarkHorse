#!/usr/bin/env python3
"""Export a transformer checkpoint (train_transformer.py, from-to policy head) for the MCTS engine
(Checkers/CheckerEngineMCTS):

    python3 Training/scripts/export_transformer.py Networks/RUN_tf_ckpt/last.pt OUT.pt

writes OUT.pt (TorchScript, for LibTorch), OUT.onnx (for TensorRT) and OUT.dht (the bare weights for the engine's
own CUDA back end, see write_dht) next to it. All map square tokens [B, 32]
(int64; 0 empty, 1 own man, 2 own king, 3 opponent man, 4 opponent king; bit squares from the mover's view, i.e.
the position colour-flipped when black is to move) to the 1024 policy logits [B, 1024] (float32; index
32 * from + to, same view). Any batch size. A net with a value head puts the value logit (mover's view, the
training target is sigmoid(eval / 127)) into output 12 (from 0 to 12: no move can go from row 0 to row 3), and
OUT.value marks the file for the engine's --net_value.

OUT.pt: weights in fp32; the engine converts the module to bf16 on a GPU. Checked here against the training model
(fp32, CPU).

OUT.onnx: TensorRT (11 and later) takes the precision of every tensor from the file, so the file is written in
the precision it runs in: fp16, with two exceptions found on the 16 x 512 net (2026-12-12, TensorRT 11.5):
  - the layer norms run in fp32: the residual stream reaches |x| ~ 3,900 and a token's sum of squares ~ 3e7,
    beyond the fp16 range (65,504); with fp16 layer norms some builds gave wrong logits (differences > 12);
  - the policy head is written as multiply + sum, not as a matrix product: once TensorRT fuses the attention
    layers (it does in fp16 and bf16) it compiles the head's matrix product wrongly, in every precision of the
    head (same top move as fp32 in 29 % of positions; every block's output was still right).
The engine therefore checks every TensorRT plan it builds against the TorchScript file before using it.
"""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


class Norm32(nn.Module):
    """a layer norm computed in fp32 inside a net of another precision"""

    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, h):
        return self.norm(h.float()).to(h.dtype)


class InferBlock(nn.Module):
    def __init__(self, b, heads):
        super().__init__()
        self.n1, self.n2, self.qkv, self.proj, self.ff = b.n1, b.n2, b.qkv, b.proj, b.ff
        self.smol = getattr(b, "smol", None)   # --smolgen
        self.heads = heads
        self.dim = b.proj.out_features
        # --canon c (board mixing before the feed-forward layer): y + w0 y + sum_d w_d y[neighbour d], weights [5, dim]
        mc = getattr(b, "mix_c", None)
        self.mix_w = None if mc is None else nn.Parameter(mc.w.detach().clone().view(5, -1), requires_grad=False)
        if mc is not None:
            # the neighbours as a 0 / 1 matrix [4 * 32, 32] (row 32 d + t: the d-neighbour of t; none: a zero row),
            # not as an index: LibTorch's module.to(bf16) converts every tensor of the module, integers too
            sel = torch.zeros(4 * 32, 33)
            sel[torch.arange(4 * 32), mc.nb.t().reshape(-1)] = 1.0
            self.register_buffer("mix_sel", sel[:, :32].contiguous(), persistent=False)

    def board_mix(self, y):
        # the same as train_transformer.BoardMix, written for tracing and ONNX (fixed sizes except the batch); the
        # product with the 0 / 1 matrix picks single values (exact in every precision)
        w = self.mix_w.type_as(y)
        nb = torch.matmul(self.mix_sel.type_as(y), y).view(-1, 4, 32, self.dim)   # [B, 4, 32, D]
        return y + y * w[0] + (nb * w[1:].view(1, 4, 1, self.dim)).sum(1)

    def forward(self, h, smol_shared=None):
        # fixed sizes except the batch (-1): the trace then works for every batch size
        x = self.n1(h)
        q, k, v = self.qkv(x).view(-1, 32, 3, self.heads, self.dim // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        # type_as, not .to(q.dtype): a trace records the dtype as a constant (fp32), and the engine runs the module
        # in bf16 (LibTorch back end)
        bias = self.smol(x, smol_shared).type_as(q) if self.smol is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(-1, 32, self.dim)
        h = h + self.proj(a)
        y = self.n2(h)
        if self.mix_w is not None:
            y = self.board_mix(y)
        return h + self.ff(y)


class InferPolicy(nn.Module):
    def __init__(self, m, heads, product_head=True):
        super().__init__()
        assert m.head == "ft", "the MCTS engine needs the from-to head (captures)"
        assert not getattr(m, "board_embed", 0), "nets with --board-embed are not exported yet (training-side experiment)"
        assert getattr(m.blocks[0], "gate", None) is None, \
            "nets with --attn-gate are not exported (training-side experiment)"
        assert getattr(m, "mg", None) is None, "nets with --move-graph are not exported yet (training-side experiment)"
        assert not getattr(m, "value_residual", False), "nets with --value-residual are not exported (training-side experiment)"
        b0 = m.blocks[0]
        assert getattr(b0, "qn", None) is None and getattr(b0, "mix_a", None) is None \
            and not getattr(b0, "softpick", False), \
            "nets with --qk-norm / --canon a / --softpick are not exported (training-side experiment; --canon c is)"
        self.tok, self.sq, self.norm, self.pq, self.pk = m.tok, m.sq, m.norm, m.pq, m.pk
        self.pe = m.pe if getattr(m, "pe", None) is not None else nn.Identity()   # --pol-embed (Lc0's policy embedding)
        self.blocks = nn.ModuleList(InferBlock(b, heads) for b in m.blocks)
        self.smol_gen = getattr(m, "smol_gen", None)
        self.scale = float(m.scale)
        self.product_head = product_head
        self.val = getattr(m, "val", None)   # value head (None: policy only)
        self.value_flat = getattr(m, "value_head", "mean") == "flat"
        # categorical value head (--value-bins): the value output is the logit of the buckets' mean win probability
        self.value_bins = int(getattr(m, "value_bins", 0) or 0)


    def forward(self, t):
        h = self.tok(t) + self.sq
        for b in self.blocks:
            h = b(h, self.smol_gen)
        hn = self.norm(h)
        h = self.pe(hn)
        q, k = self.pq(h), self.pk(h)
        if self.product_head:
            pol = torch.bmm(q, k.transpose(1, 2))
        else:   # the same numbers without a matrix product (TensorRT, see above)
            pol = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1)
        pol = pol.reshape(-1, 1024) * self.scale
        if self.val is not None:
            z = self.val(hn if self.value_flat else hn.mean(1))
            if self.value_bins:   # in fp32 also in an fp16 export (TensorRT): softmax, mean, logit
                zf = z.float()   # bucket centres (i + 0.5) / N built from z: a traced constant would stay on the CPU
                cent = (torch.ones_like(zf).cumsum(-1) - 0.5) / self.value_bins
                pr = (torch.softmax(zf, -1) * cent).sum(-1).clamp(1e-6, 1 - 1e-6)
                z = torch.log(pr) - torch.log1p(-pr)
            v = z.reshape(-1, 1).type_as(pol)
            pol = torch.cat([pol[:, :VALUE_SLOT], v, pol[:, VALUE_SLOT + 1:]], 1)
        return pol.float()


VALUE_SLOT = 12


def reference(m, t):
    """the training model's outputs in the exported layout"""
    pol, v = m(t)
    pol = pol.float().clone()
    if v is not None:
        pol[:, VALUE_SLOT] = v.float()
    return pol


DHT_MAGIC = 0x46544844   # "DHTF"


def dht_tensors(m):
    """the net's tensors in the file's order (TfWeights.cpp reads them in the same order)"""
    out = [m.tok.weight, m.sq]
    for b in m.blocks:
        out += [b.n1.weight, b.n1.bias, b.qkv.weight, b.qkv.bias, b.proj.weight, b.proj.bias, b.n2.weight, b.n2.bias]
        if getattr(b, "mix_c", None) is not None:   # board mixing before the feed-forward layer: [5, dim]
            out.append(b.mix_c.w)
        out += [b.ff[0].weight, b.ff[0].bias, b.ff[2].weight, b.ff[2].bias]
        if b.smol is not None:
            s = b.smol
            out += [s.compress.weight, s.hidden.weight, s.hidden.bias, s.ln1.weight, s.ln1.bias, s.gen_from.weight,
                    s.gen_from.bias, s.ln2.weight, s.ln2.bias]
    if m.smol_gen is not None:
        out.append(m.smol_gen.weight)
    out += [m.norm.weight, m.norm.bias]
    if m.pe is not None:
        out += [m.pe[0].weight, m.pe[0].bias]
    out += [m.pq.weight, m.pq.bias, m.pk.weight, m.pk.bias]
    if m.val is not None:
        out += [p for p in m.val.parameters()]   # flat: 32 x d, 128 x 1024, 1 x 128; mean: 128 x d, 1 x 128
        # (categorical value head: the last layer is N x 128 and N biases)
    return out


def dht_checksum(payload):
    """sum of the little-endian 32-bit words, word i weighted by 2 i + 1, mod 2^64"""
    import numpy as np
    w = np.frombuffer(payload + b"\0" * (-len(payload) % 4), dtype="<u4").astype(np.uint64)
    return int((w * (np.arange(len(w), dtype=np.uint64) * np.uint64(2) + np.uint64(1))).sum(dtype=np.uint64))


def write_dht(m, a, out, fp16=True):
    """OUT.dht: 16 little-endian uint32 (magic, version 1 (+ 256: board mixing before the feed-forward layer,
    --canon c; its weights [5, dim] follow each block's second layer norm), layers, dim, heads, ff factor, policy head dim, smolgen
    channels (0 = no smolgen) / hidden / gen, value head (0 none, 1 mean, 2 flat; + 256 x N for a categorical head
    with N buckets), policy embedding (0 = none),
    dtype (0 fp32, 1 fp16), value output slot, tokens, token kinds), the tensors of dht_tensors row-major in that
    dtype, a uint64 checksum (dht_checksum of everything before it). fp16 is what the back end computes with."""
    ffh = a.get("ff_hidden", 0)     # header: a factor <= 16, or the hidden width itself (a multiple of 64)
    if a.get("ffn", "gelu") != "gelu" or a.get("board_embed", 0) or a.get("attn_gate", "off") != "off" \
            or a.get("move_graph", False) or a.get("value_residual", False) \
            or a.get("qk_norm", False) or a.get("canon", "") not in ("", "c") or a.get("softpick", False) \
            or (a.get("value_bins", 0) and m.value_head != "flat") or (ffh and (ffh % 64 or ffh <= 16)):
        print(f"no {out}: the engine's own back end knows only the token + square embedding and the plain GELU "
              f"feed-forward layer (4 x dim, or a hidden width that is a multiple of 64)")
        return
    import struct
    import numpy as np
    sm = (a["smolgen_channels"], a["smolgen_hidden"], a["smolgen_gen"]) if a.get("smolgen") else (0, 0, 0)
    vh = 0 if m.val is None else (2 if m.value_head == "flat" else 1)
    vh |= int(a.get("value_bins", 0) or 0) << 8   # categorical value head: bucket count in the upper bits
    version = 1 + (256 if a.get("canon", "") == "c" else 0)
    head = struct.pack("<16I", DHT_MAGIC, version, a["layers"], a["dim"], a["heads"], ffh or a.get("ff", 4), a.get("head_dim", 64),
                       sm[0], sm[1], sm[2], vh, a.get("pol_embed", 0), 1 if fp16 else 0, VALUE_SLOT, 32, 5)
    dt = "<f2" if fp16 else "<f4"
    payload = head + b"".join(t.detach().float().numpy().astype(dt).tobytes() for t in dht_tensors(m))
    with open(out, "wb") as f:
        f.write(payload)
        f.write(struct.pack("<Q", dht_checksum(payload)))


def round_fp16(m):
    """the model with every weight rounded to fp16, as the engine reads them from OUT.dht (fp32 arithmetic)"""
    r = copy.deepcopy(m)
    with torch.no_grad():
        for p in r.parameters():
            p.copy_(p.half().float())
    return r


def export_onnx(m, heads, out):
    inf = InferPolicy(copy.deepcopy(m), heads, product_head=False).eval().to(torch.float16)
    for b in inf.blocks:
        b.n1, b.n2 = Norm32(b.n1.float()), Norm32(b.n2.float())
        if b.smol is not None:
            b.smol.ln1, b.smol.ln2 = Norm32(b.smol.ln1.float()), Norm32(b.smol.ln2.float())
    inf.norm = Norm32(inf.norm.float())
    with torch.no_grad():
        torch.onnx.export(inf, (torch.randint(0, 5, (3, 32)),), out, input_names=["tokens"], output_names=["logits"],
                          dynamic_axes={"tokens": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                          dynamo=False)
        # the exported graph cannot be run here (no ONNX runtime); the same module in PyTorch must agree with fp32
        t = torch.randint(0, 5, (64, 32))
        try:
            return float((inf(t) - reference(m, t)).abs().max())
        except RuntimeError:    # an operation without an fp16 CPU kernel in this PyTorch
            return None


def load_model(checkpoint):
    """(model in eval mode, its args, the checkpoint) of a train_transformer.py checkpoint"""
    import train_transformer as T
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ck["args"]
    has_value = any(k.startswith("val.") for k in ck["model"])
    m = T.CheckersTransformer(layers=a["layers"], dim=a["dim"], heads=a["heads"], ff=a.get("ff", 4), value=has_value,
                              head=a.get("head", "ft"), head_dim=a.get("head_dim", 64),
                              value_head=a.get("value_head", "mean"), pol_embed=a.get("pol_embed", 0),
                              smolgen=(a["smolgen_channels"], a["smolgen_hidden"], a["smolgen_gen"]) if a.get("smolgen") else None,
                              ffn=a.get("ffn", "gelu"), ff_hidden=a.get("ff_hidden", 0),
                              board_embed=a.get("board_embed", 0), board_embed_ff=a.get("board_embed_ff", 0),
                              attn_gate=a.get("attn_gate", "off"), value_bins=a.get("value_bins", 0),
                              move_graph=a.get("move_graph", False), value_residual=a.get("value_residual", False),
                              qk_norm=a.get("qk_norm", False), canon=a.get("canon", ""), softpick=a.get("softpick", False),
                              move_value=a.get("move_value_dim", 64) if a.get("move_value", "off") != "off" else 0)
    m.load_state_dict(ck["model"])
    if m.mv is not None:
        print("note: the net has a move-score head (--move-value); the engine files carry the policy and value "
              "heads only", flush=True)
    m.eval()
    return m, a, ck


def main():
    if len(sys.argv) != 3 or not sys.argv[2].endswith(".pt"):
        sys.exit(__doc__)
    m, a, ck = load_model(sys.argv[1])
    has_value = m.val is not None
    inf = InferPolicy(m, a["heads"]).eval()
    with torch.no_grad():
        traced = torch.jit.trace(inf, torch.randint(0, 5, (3, 32)))
        traced.save(sys.argv[2])
        back = torch.jit.load(sys.argv[2])
        worst = 0.0
        for B in (1, 7, 64):
            t = torch.randint(0, 5, (B, 32))
            ref = reference(m, t)
            worst = max(worst, float((back(t) - ref).abs().max()))
    n = sum(p.numel() for p in inf.parameters())
    print(f"exported {a['layers']} x {a['dim']} ({a['heads']} heads, {n / 1e6:.2f}M parameters, step {ck.get('step')}) "
          f"to {sys.argv[2]} ({os.path.getsize(sys.argv[2]) / 1e6:.1f} MB); max |logit difference| vs the training "
          f"model at batch 1 / 7 / 64: {worst:.2e}")
    if worst > 1e-3:
        sys.exit("export check FAILED")
    value_file = sys.argv[2][:-3] + ".value"
    if has_value:
        with open(value_file, "w") as f:
            f.write(f"value head ({a.get('value_head', 'mean')}): logit in output {VALUE_SLOT}\n")
        print(f"value head exported (output {VALUE_SLOT}); wrote {value_file}")
    elif os.path.exists(value_file):
        os.remove(value_file)
    dht_file = sys.argv[2][:-3] + ".dht"
    write_dht(m, a, dht_file)
    with torch.no_grad():
        t = torch.randint(0, 5, (64, 32))
        d16 = float((reference(round_fp16(m), t) - reference(m, t)).abs().max())
    print(f"exported {dht_file} (weights in fp16, {os.path.getsize(dht_file) / 1e6:.1f} MB); fp16 weights with fp32 "
          f"arithmetic vs the training model, 64 random positions: max |logit difference| {d16:.3f}")
    onnx_file = sys.argv[2][:-3] + ".onnx"
    diff = export_onnx(m, a["heads"], onnx_file)
    print(f"exported {onnx_file} (fp16, layer norms fp32, {os.path.getsize(onnx_file) / 1e6:.1f} MB); the fp16 module "
          f"in PyTorch vs the training model, 64 random positions: max |logit difference| "
          + ("not run (no fp16 CPU kernels)" if diff is None else f"{diff:.3f}"))
    if diff is not None and diff > 1.0:
        sys.exit("ONNX export check FAILED")


if __name__ == "__main__":
    main()
