#!/usr/bin/env python3
"""Research net (never used in the engine): a transformer over the 32 dark squares with a policy head
and a value head, trained on the POL1 policy data (root value + scores of all children). Measures how
much of the label quality a large net can learn, compared with the embedded NNUE value and policy nets
evaluated on the same validation batches by the same metric code.

    ~/training/bin/python train_transformer.py --run tf8x256 [--layers 8 --dim 256 --heads 8]
        [--train /home/leaguerobin/DarkHorse/TrainingData/train.children.samples --positions 300000000 --epochs 1]
        [--val ../TrainingData/new.val.children.samples] [--resume]
        [--train-chunks DIR [--chunk-count N] [--chunk-wait] [--movegen PATH]]   instead of --train
        [--captures caps.train.cap1 --captures-val caps.val.cap1 --capture-frac 0.072]

Input: one token per square (empty / own man / own king / opponent man / opponent king), side to move
always "white" as in the data; learned square embeddings. Policy (--head ft, default): one logit per
from-to square pair, 32 x 32 = 1024, from a bilinear query-key product of the from and to tokens (Lc0
style), masked to the legal moves; quiet moves map from the data's 128 codes (4 * from + direction) to
32 * from + to, captures come from a CAP1 file (scripts/capture_data.py, --captures). --head enc = the
old head (4 logits per square token = the 128 codes, quiet moves only).
Value: mean over the tokens -> MLP -> logit (--value-head mean), or every token -> 32 numbers, all 32 x 32
together -> MLP -> logit (--value-head flat, keeps which square says what; Lc0's value head). Loss
(--value-loss): mse = the NNUE value net's loss, (sigmoid(logit) - sigmoid(value / 127))^2; ce = cross-entropy
of the same two win probabilities (the two-outcome form of Lc0's WDL loss). --value-weight scales it against
the policy CE. Lc0 / AlphaZero use 1 x policy CE + 1 x value loss with the value on a -1..+1 scale, which is
weight 4 for mse here (ce: 1); at weight 50 the value gradient on the trunk is ~13x the policy's and the
policy learns much more slowly (measured 2026-12-12). The reported "value loss" is always the mse.
Policy loss as train_policy.py: soft label softmax(q / 20), rows with >= 2 moves. --pol-embed N puts Lc0's
"policy embedding" (dense N + activation per square) in front of the query / key projections.
--smolgen: Lc0's "smolgen", a position-dependent attention bias per layer and head: the layer's normalised input
is compressed to --smolgen-channels numbers per square, all 32 squares -> dense --smolgen-hidden + swish + layer
norm -> dense heads x --smolgen-gen + swish + layer norm -> per head a shared dense (one for all layers, no bias)
-> 32 x 32 bias, added to the scaled attention logits (Lc0 defaults 16 / 128 / 128).
A value head for a net trained without one: --init-from CKPT loads its weights (the value head starts fresh),
--freeze-trunk then trains the value head alone (everything else fixed: the policy stays exactly as it was).
--train-chunks DIR: the training data is a series of chunk files read in order instead of one file, e.g. the
relabelling run's output (DIR/data.cN.dhz packed, or data.cN.children.samples; Experimental.ChunkedPolicyDataSet):
each chunk once per pass, packed chunks are unpacked one ahead with `movegen unpack` (--movegen, default
Rust/target/release/movegen or $DH_MOVEGEN) into --chunk-scratch (default DIR/.unpacked/<run>) and deleted after use.
A pass = all chunks from --chunk-first (--chunk-count of them, default: all that are there), or --positions.
--chunk-wait: a chunk that is not there yet is waited for (training next to a running relabelling; give
--chunk-count and, for an exact schedule, --positions). --resume continues in the chunk the run had reached.
Log: exp_logs/<run>.log, checkpoint Networks/<run>_tf_ckpt/last.pt (every --eval-every steps).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Experimental as E  # noqa: E402
import string_sum  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VALUE_REF = os.path.join(HERE, "vast_sync/Networks/value4b_res8_lk01_3997.5M_ckpt/last.ckpt")   # embedded value net (SWA)
POLICY_REF = os.path.join(HERE, "vast_sync/Networks/policy_ft8_1B40_998.5M_ckpt/last.ckpt")     # embedded policy net (EMA)
EVAL_SCALE = 127.0
TEMPERATURE = 20.0
LABEL_TEMP = 20.0   # the training target's temperature (--label-temp); validation always uses TEMPERATURE
POLICY_CLAMP = 0.0  # --policy-clamp: move scores clamped to +-C before the training target (0 = off)
TIE_TOL = 10.0
BLUNDER = 50.0


# the data's quiet-move code e = 4 * from + direction -> from-to index 32 * from + to (white's view, as the
# engine's Move::get_move_encoding; checked against the engine's --children_ft output). -1: no such move.
_L3, _L5, _R3, _R5 = 14737632, 117901063, 117901056, 3772834016


def _enc_to_ft(e):
    f, d = divmod(e, 4)
    m = 1 << f
    t = {0: ((m & _L3) << 3) | ((m & _L5) << 5), 1: m << 4, 2: m >> 4, 3: ((m & _R3) >> 3) | ((m & _R5) >> 5)}[d]
    t &= 0xFFFFFFFF
    return 32 * f + t.bit_length() - 1 if t else -1


ENC2FT = torch.tensor([_enc_to_ft(e) for e in range(128)], dtype=torch.long)
ENC_VALID = ENC2FT >= 0
assert len(set(ENC2FT[ENC_VALID].tolist())) == int(ENC_VALID.sum()), "the quiet table must be one-to-one"


def enc_to_ft(t, fill):
    """[B, 128] per-code values -> [B, 1024] per from-to pair (codes without a move dropped, rest = fill)"""
    out = torch.full((t.shape[0], 1024), fill, dtype=t.dtype, device=t.device)
    out[:, ENC2FT[ENC_VALID].to(t.device)] = t[:, ENC_VALID.to(t.device)]
    return out


def tokens_from_bitboards(wp, bp, k):
    """mover's-view bitboards [B] (int64) -> square states [B, 32] (as tokens_from_inputs)"""
    sh = torch.arange(32, device=wp.device)
    bit = lambda v: (v[:, None] >> sh) & 1   # noqa: E731
    kk = bit(k)
    return (bit(wp) * (1 + kk) + bit(bp) * (3 + kk)).long()


def tokens_from_inputs(x):
    """the 120 NNUE inputs -> square states [B, 32] (0 empty, 1 own man, 2 own king, 3 opp man, 4 opp king)"""
    B = x.shape[0]
    t = torch.zeros(B, 32, dtype=torch.long, device=x.device)
    t[:, 4:32] += 1 * x[:, 0:28].long()      # white (mover) men on squares 4..31
    t[:, 0:28] += 3 * x[:, 28:56].long()     # black men on squares 0..27
    t += 2 * x[:, 56:88].long()              # white kings
    t += 4 * x[:, 88:120].long()             # black kings
    return t


class Smolgen(nn.Module):
    """Lc0's smolgen (per layer): the layer's normalised input [B, 32, d] -> attention bias [B, heads, 32, 32];
    the last projection (gen sz -> 32 x 32) is shared by all layers and passed in"""

    def __init__(self, d, heads, channels=16, hidden=128, gen=128):
        super().__init__()
        self.compress = nn.Linear(d, channels, bias=False)
        self.hidden = nn.Linear(32 * channels, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.gen_from = nn.Linear(hidden, heads * gen)
        self.ln2 = nn.LayerNorm(heads * gen)
        self.heads, self.gen = heads, gen

    def forward(self, x, shared):
        c = self.compress(x).flatten(1)                          # [B, 32 * channels]
        g = self.ln1(F.silu(self.hidden(c)))
        g = self.ln2(F.silu(self.gen_from(g))).view(-1, self.heads, self.gen)
        return shared(g).view(-1, self.heads, 32, 32)            # added to q.k / sqrt(head dim)


class QatLinear(nn.Linear):
    """A block's matrix product with its operands rounded as the int8 kernels would round them (the training side
    of scripts/tf_int8_study.py): input codes round((x - m) * r) clamped to [lo, hi], weight codes
    round(W * s / step) with one step per output row (largest |W * s| / 127), s = 1 / (r * D) the per-channel
    prescale and D the input step; gradients pass straight through the rounding. m, r, D, lo, hi are fixed
    (fitted to the starting net on calibration positions); the weight step follows the weights. The parameters
    keep the plain layer's names; the fixed numbers are not part of the state dict (checkpoint key int8_q)."""

    def set_q(self, m, r, D, lo, hi):
        dev = self.weight.device
        self.register_buffer("q_m", m.detach().float().clone().to(dev), persistent=False)
        self.register_buffer("q_r", r.detach().float().clone().to(dev), persistent=False)
        self.register_buffer("q_s", (1.0 / (r.detach().float() * float(D))).to(dev), persistent=False)
        self.q_D, self.q_lo, self.q_hi = float(D), float(lo), float(hi)
        return self

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):   # the rounding in fp32, the product as the net's others
            W = self.weight.float()
            ws = W * self.q_s
            step = (ws.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127).detach()
            bias = self.bias.float() + W @ self.q_m
            if torch.is_grad_enabled():
                c0 = (x.float() - self.q_m) * self.q_r
                inside = ((c0 >= self.q_lo) & (c0 <= self.q_hi)).detach()
                g = c0 * inside               # carries the gradient: 1 inside the code range, 0 where it clips
                xq = (torch.clamp(c0.detach(), self.q_lo, self.q_hi).round_() + (g - g.detach())) * self.q_D
                wc = ws / step
                wq = (torch.round(wc).detach() + (wc - wc.detach())) * step   # exactly the codes; gradient 1
            else:                             # evaluation: one fp32 copy of the input, rounded in place
                xq = (x.float() - self.q_m).mul_(self.q_r).clamp_(self.q_lo, self.q_hi).round_().mul_(self.q_D)
                wq = torch.round(ws / step) * step
        return F.linear(xq, wq, bias)


QAT_SITES = {"qkv": lambda b: ("qkv", None), "proj": lambda b: ("proj", None), "ff1": lambda b: ("ff", 0),
             "ff2": lambda b: ("ff", 2)}


def int8_qat_fit(model, recipe, a, dev, rows=8192, cal_batch=512, cal_batches=64):
    """the recipe's fixed numbers for the net as it is: statistics of every product's input on the first positions
    of the training files, then the fit of scripts/tf_int8_study.py (the same positions and code as its tables).
    Returns one dict per quantised product: kind, layer, m, r, D, lo, hi."""
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import tf_int8_study as Q
    spec = dict(kv.split("=") for kv in recipe.split(",") if kv)
    calib = [b["t"] for b in Q.load_quiet(a.train, cal_batch, cal_batches, dev)["batches"]]
    if a.captures:
        calib += [b["t"] for b in Q.load_caps(a.captures, cal_batch, max(1, 2048 // cal_batch), dev)["batches"]]
    plain = [(b.qkv, b.proj, b.ff[0], b.ff[2]) for b in model.blocks]
    sites = Q.wrap(model)
    out = []
    with torch.no_grad():
        for s in sites:
            s.mode, s.take = "collect", -(-rows // len(calib))
        Q.run_tokens(model, calib, dev)
        for s in sites:
            s.mode, s.take = "float", 0
            s.X = torch.cat(s.rows)[:rows]
            s.rows = []
            Q.fit(s, Q.site_spec(spec, s.kind), dev)
            if s.q is not None:
                if s.q["act"] != "int":
                    raise SystemExit("--int8-qat: the recipe must give int8 operands (a=s8 or a=u8)")
                out.append(dict(kind=s.kind, layer=s.layer, m=s.q["m"].float().cpu(), r=s.q["r"].float().cpu(),
                                D=float(s.q["D"]), lo=float(s.q["lo"]), hi=float(s.q["hi"])))
    for b, (qkv, proj, f0, f2) in zip(model.blocks, plain):   # the plain layers back
        b.qkv, b.proj, b.ff[0], b.ff[2] = qkv, proj, f0, f2
    return out


def int8_qat_apply(model, qlist):
    """replace the listed products by QatLinear layers that share the plain layers' parameters"""
    for q in qlist:
        b = model.blocks[q["layer"]]
        name, idx = QAT_SITES[q["kind"]](b)
        lin = getattr(b, name) if idx is None else getattr(b, name)[idx]
        ql = QatLinear(lin.in_features, lin.out_features).to(lin.weight.device)
        ql.weight, ql.bias = lin.weight, lin.bias
        ql.set_q(q["m"], q["r"], q["D"], q["lo"], q["hi"])
        if idx is None:
            setattr(b, name, ql)
        else:
            getattr(b, name)[idx] = ql


class Gated(nn.Module):
    """activation of a gated feed-forward layer: the first layer's output is two halves [a | b];
    swiglu: silu(a) * b (Shazeer 2020, "GLU variants improve transformer"; LLaMA),
    glu: a * sigmoid(b) (what Lc0's BT6 format calls its sigmoid-gated FFN)"""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        a, b = x.chunk(2, -1)
        return F.silu(a) * b if self.kind == "swiglu" else a * torch.sigmoid(b)


class ReLU2(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


def gated_hidden(d, ff):
    """hidden width of a gated feed-forward layer with about the weights of the plain one (three matrices
    instead of two: 2/3 of ff * d), rounded down to a multiple of 32: 672 for d 256, 1,344 for d 512"""
    return (2 * ff * d // 3) // 32 * 32


def _move_graph_tables():
    """square geometry in the mover's view (bit i = square i + 1, the mover's men move to lower rows): for every square
    and diagonal direction (up-left, up-right, down-left, down-right) the neighbour and the square two steps away
    (32 = off the board), and the one-hot matrices [4, 32, 32] of both"""
    rc = {i: (i // 4, 2 * (i % 4) + (1 if (i // 4) % 2 == 0 else 0)) for i in range(32)}
    sq = {v: k for k, v in rc.items()}
    dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    n1 = torch.full((32, 4), 32, dtype=torch.long)
    n2 = torch.full((32, 4), 32, dtype=torch.long)
    for i in range(32):
        r, c = rc[i]
        for d, (dr, dc) in enumerate(dirs):
            n1[i, d] = sq.get((r + dr, c + dc), 32)
            n2[i, d] = sq.get((r + 2 * dr, c + 2 * dc), 32)
    def onehot(n):
        m = torch.zeros(4, 32, 33)
        m.scatter_(2, n.t().unsqueeze(-1), 1.0)
        return m[:, :, :32]
    return n1, n2, onehot(n1), onehot(n2)


MOVE_GRAPH_CHANNELS = 14


def move_graph_channels(t, n1, n2, p1, p2):
    """square states [B, 32] -> relation channels [B, 14, 32, 32] (query square i, key square j), 0 / 1:
    diagonal neighbours, squares two steps apart (both fixed), then for the side to move and for the opponent: a
    step i -> j is possible (a man forwards, a king any way, j empty), a jump i -> j (over a piece of the other side),
    the piece on i can capture the piece on j; the six position channels also transposed (j -> i). Steps are listed
    even when a capture is compulsory."""
    B = t.shape[0]
    tp = torch.cat([t, t.new_full((B, 1), 5)], 1)            # 5 = off the board (neither empty nor a piece)
    own, opp = (tp == 1) | (tp == 2), (tp == 3) | (tp == 4)
    own_k, opp_k, empty = tp == 2, tp == 4, tp == 0
    a1 = lambda m: m[:, n1]   # noqa: E731   [B, 32, 4]: the neighbour in each direction
    a2 = lambda m: m[:, n2]   # noqa: E731
    up = torch.tensor([True, True, False, False], device=t.device)   # forward for the side to move
    mov_m = own[:, :32, None] & (up | own_k[:, :32, None])
    mov_o = opp[:, :32, None] & (~up | opp_k[:, :32, None])
    step_m, step_o = mov_m & a1(empty), mov_o & a1(empty)
    jump_m, jump_o = mov_m & a1(opp) & a2(empty), mov_o & a1(own) & a2(empty)
    dt = p1.dtype
    rel = lambda c, p: torch.einsum("bid,dij->bij", c.to(dt), p)   # noqa: E731
    dyn = torch.stack([rel(step_m, p1), rel(jump_m, p2), rel(jump_m, p1),
                       rel(step_o, p1), rel(jump_o, p2), rel(jump_o, p1)], 1)          # [B, 6, 32, 32]
    fixed = torch.stack([p1.sum(0), p2.sum(0)]).clamp(max=1).unsqueeze(0).expand(B, -1, -1, -1)
    return torch.cat([fixed, dyn, dyn.transpose(2, 3)], 1)


class BoardMix(nn.Module):
    """--canon (after "Canon layers", Physics of Language Models 4.1, 2025, put on the board): x + w0 * x + sum over the
    four diagonal directions of w_d * x[neighbour in direction d] (a missing neighbour counts as 0), one weight per
    direction and channel. Starts at zero = the identity; the weights are one flat vector (AdamW, not Muon / SOAP)."""
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(5 * d))
        self.register_buffer("nb", _move_graph_tables()[0], persistent=False)   # [32, 4], 32 = off the board
        # the same table and its inverse in int32 for the fused op (inv[u, d] = the square whose d-neighbour is u)
        nb = self.nb.tolist()
        inv = [[32] * 4 for _ in range(32)]
        for t in range(32):
            for d in range(4):
                if nb[t][d] < 32:
                    inv[nb[t][d]][d] = t
        self.register_buffer("nb32", self.nb.to(torch.int32), persistent=False)
        self.register_buffer("inv32", torch.tensor(inv, dtype=torch.int32), persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        w = self.w.view(5, D).to(x.dtype)
        xp = torch.cat([x, x.new_zeros(B, 1, D)], 1)
        nb = xp[:, self.nb]                                                     # [B, 32, 4, D]
        return x + x * w[0] + (nb * w[1:]).sum(2)


# --canon on the GPU: LayerNorm + BoardMix as one Triton op (fused_mix.py; same result up to fp32 rounding, about half
# the cost of the separate steps); --no-fused-mix or no Triton: the plain PyTorch steps
FUSED_MIX = True
try:
    import fused_mix
except Exception as _e:     # noqa: BLE001
    FUSED_MIX = False


def softpick_attention(q, k, v, bias):
    """--softpick (Zuhri et al. 2025): softmax replaced by relu(e^s - 1) / sum |e^s - 1|, computed as
    relu(e^(s-m) - e^-m) / sum |e^(s-m) - e^-m| with m = max(row max, 0) (exact, no overflow); in fp32"""
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * q.shape[-1] ** -0.5
    if bias is not None:
        s = s + bias.float()
    m = s.amax(-1, keepdim=True).clamp(min=0).detach()
    e = torch.exp(s - m) - torch.exp(-m)
    w = F.relu(e) / (e.abs().sum(-1, keepdim=True) + 1e-6)
    return torch.matmul(w.to(v.dtype), v)


class Block(nn.Module):
    def __init__(self, d, heads, ff, smolgen=None, ffn="gelu", ff_hidden=0, attn_gate="off", value_residual=False,
                 qk_norm=False, canon="", softpick=False):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        if ffn in ("gelu", "relu2"):   # relu2: relu(x)^2 (Primer, So et al. 2021; modded-NanoGPT)
            hid = ff_hidden or ff * d
            self.ff = nn.Sequential(nn.Linear(d, hid), nn.GELU() if ffn == "gelu" else ReLU2(), nn.Linear(hid, d))
        else:   # ff[0] gives both halves, ff[2] reads the gated product (same module names as the plain layer)
            hid = ff_hidden or gated_hidden(d, ff)
            self.ff = nn.Sequential(nn.Linear(d, 2 * hid), Gated(ffn), nn.Linear(hid, d))
        self.heads = heads
        self.smol = Smolgen(d, heads, *smolgen) if smolgen else None
        # gated attention (--attn-gate; Lc0 BT6, Qwen's "gated attention" 2025): the attention output times
        # sigmoid(linear(normed block input)), one gate per channel (elem) or per head (head), before the projection.
        # Created last, so a net without it starts exactly as before (same seed).
        self.attn_gate = attn_gate
        self.gate = None if attn_gate == "off" else nn.Linear(d, d if attn_gate == "elem" else heads)
        # value residual (--value-residual; Zhou et al. 2024 "Value residual learning", modded-NanoGPT): the attention
        # values are mixed with the first block's, v + lam * (v1 - v), one learned lam per block (start 0.5)
        self.vres = nn.Parameter(torch.tensor(0.5)) if value_residual else None
        # --qk-norm (OLMo 2, Qwen3): queries and keys RMS-normalised per head (one learned gain per head channel,
        # shared by the heads) before the attention; --canon a / c / ac: BoardMix on the normed input of the
        # attention (a) and / or of the feed-forward layer (c); --softpick: softpick instead of the softmax.
        # All created last and without random numbers, so a net without them starts exactly as before.
        self.qn = nn.RMSNorm(d // heads) if qk_norm else None
        self.kn = nn.RMSNorm(d // heads) if qk_norm else None
        self.mix_a = BoardMix(d) if "a" in canon else None
        self.mix_c = BoardMix(d) if "c" in canon else None
        self.softpick = softpick

    def forward(self, h, smol_shared=None, extra_bias=None, v1=None):
        B, T, D = h.shape
        if self.mix_a is not None and FUSED_MIX and h.is_cuda:
            x = fused_mix.ln_mix(h, self.n1, self.mix_a)
        else:
            x = self.n1(h)
            if self.mix_a is not None:
                x = self.mix_a(x)
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if self.qn is not None:
            q, k = self.qn(q), self.kn(k)
        v_own = v
        if v1 is not None:
            v = v + self.vres.to(v.dtype) * (v1 - v)
        bias = self.smol(x, smol_shared).to(q.dtype) if self.smol is not None else None
        if extra_bias is not None:   # --move-graph: [B, heads, 32, 32]
            bias = extra_bias.to(q.dtype) if bias is None else bias + extra_bias.to(q.dtype)
        if self.softpick:
            a = softpick_attention(q, k, v, bias).transpose(1, 2)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2)   # [B, T, heads, D / heads]
        if self.gate is not None:
            g = torch.sigmoid(self.gate(x))
            a = a * (g.view(B, T, self.heads, D // self.heads) if self.attn_gate == "elem" else g.unsqueeze(-1))
        a = a.reshape(B, T, D)
        h = h + self.proj(a)
        if self.mix_c is not None and FUSED_MIX and h.is_cuda:
            y = fused_mix.ln_mix(h, self.n2, self.mix_c)
        else:
            y = self.n2(h)
            if self.mix_c is not None:
                y = self.mix_c(y)
        h = h + self.ff(y)
        return (h, v_own) if self.vres is not None else h


class CheckersTransformer(nn.Module):
    def __init__(self, layers=8, dim=256, heads=8, ff=4, value=True, head="ft", head_dim=64, init="torch",
                 value_head="mean", pol_embed=0, smolgen=None, ffn="gelu", ff_hidden=0, board_embed=0,
                 board_embed_ff=0, move_value=0, attn_gate="off", value_bins=0, move_graph=False, value_residual=False,
                 qk_norm=False, canon="", softpick=False):
        super().__init__()
        self.board_embed = board_embed
        if board_embed:
            # Lc0's "dense" input embedding (BT3 / BT4, "plays as if 15 % larger for 5 % latency"): one dense layer
            # over the whole board (the 128 piece bits) gives every square board_embed numbers; joined with the
            # square's own state -> dim, activation, norm, a factor and an offset per square and channel (the
            # offset is self.sq), then a feed-forward layer (residual x alpha = (2 layers)^-0.25) with its own norm
            hid = board_embed_ff or dim
            self.be_pre = nn.Linear(32 * 4, 32 * board_embed)
            self.be_in = nn.Linear(5 + board_embed, dim)
            self.be_ln = nn.LayerNorm(dim)
            self.be_mult = nn.Parameter(torch.ones(32, dim))
            self.be_ffn = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
            self.be_ln2 = nn.LayerNorm(dim)
            self.be_alpha = (2 * layers) ** -0.25
        else:
            self.tok = nn.Embedding(5, dim)
        self.sq = nn.Parameter(torch.randn(32, dim) * 0.02)
        self.value_residual = value_residual
        self.blocks = nn.ModuleList(Block(dim, heads, ff, smolgen, ffn, ff_hidden, attn_gate, value_residual, qk_norm, canon, softpick)
                                    for _ in range(layers))
        # smolgen = (channels, hidden, gen) or None; the 32 x 32 generator is shared by all layers (as in Lc0)
        self.smol_gen = nn.Linear(smolgen[2], 32 * 32, bias=False) if smolgen else None
        self.norm = nn.LayerNorm(dim)
        self.head = head
        self.pe = None
        if head == "ft":   # logit(from, to) = q(from token) . k(to token) / sqrt(head_dim)
            if pol_embed:  # Lc0: a dense layer + activation per square before the query / key projections
                self.pe = nn.Sequential(nn.Linear(dim, pol_embed), nn.GELU())
            self.pq, self.pk = nn.Linear(pol_embed or dim, head_dim), nn.Linear(pol_embed or dim, head_dim)
            self.scale = head_dim ** -0.5
        else:
            self.pol = nn.Linear(dim, 4)
        self.value_head = value_head
        if not value:
            self.val = None
        elif value_head == "flat":   # per token dim -> 32, the 32 x 32 values together -> 128 -> 1
            self.val = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Flatten(1), nn.Linear(32 * 32, 128), nn.GELU(),
                                     nn.Linear(128, value_bins or 1))
        else:                        # mean over the tokens -> 128 -> 1
            self.val = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, value_bins or 1))
        # categorical value head (--value-bins N): N logits over equal win-probability buckets on [0, 1]; the value
        # is the distribution's mean (value() returns its logit, so every metric and caller sees a plain logit)
        self.value_bins = value_bins
        if value_bins:
            self.register_buffer("vcent", (torch.arange(value_bins) + 0.5) / value_bins, persistent=False)
        if init == "scaled":   # GPT-2 style: N(0, 0.02), zero biases, block outputs scaled by 1/sqrt(2 * layers)
            for mod in self.modules():
                if isinstance(mod, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(mod.weight, std=0.02)
                    if getattr(mod, "bias", None) is not None:
                        nn.init.zeros_(mod.bias)
            for b in self.blocks:
                nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * layers))
                nn.init.normal_(b.ff[2].weight, std=0.02 / math.sqrt(2 * layers))
        # move-score head (--move-value): a score per from-to pair, score(from, to) = base(position) +
        # q(from token) . k(to token) / sqrt(width), read as the logit of the win probability after the move
        # (= the move's label score / 127). Created last, so the rest of the net starts exactly as without it.
        self.mv = None
        if move_value:
            self.mv = nn.ModuleDict({"q": nn.Linear(dim, move_value), "k": nn.Linear(dim, move_value),
                                     "base": nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))})
            self.mv_scale = move_value ** -0.5
            if init == "scaled":
                for mod in self.mv.modules():
                    if isinstance(mod, nn.Linear):
                        nn.init.normal_(mod.weight, std=0.02)
                        nn.init.zeros_(mod.bias)
        # move-graph attention bias (--move-graph): per layer and head a learned weight for each of the relation
        # channels of move_graph_channels (which square can step to / jump to / capture which, for both sides,
        # plus the fixed geometry), added to the attention scores beside smolgen. Created last and zero, so the net
        # starts as the same net without it.
        self.mg = None
        if move_graph:
            n1, n2, p1, p2 = _move_graph_tables()
            for name, tab in (("mg_n1", n1), ("mg_n2", n2), ("mg_p1", p1), ("mg_p2", p2)):
                self.register_buffer(name, tab, persistent=False)
            self.mg = nn.ModuleList(nn.Linear(MOVE_GRAPH_CHANNELS, heads, bias=False) for _ in range(layers))
            for lin in self.mg:
                nn.init.zeros_(lin.weight)

    def embed(self, t):
        """square states [B, 32] -> the residual stream's start [B, 32, dim]"""
        if not self.board_embed:
            return self.tok(t) + self.sq
        oh = F.one_hot(t, 5).to(self.sq.dtype)                                   # [B, 32, 5]
        p = self.be_pre(oh[..., 1:].flatten(1)).view(-1, 32, self.board_embed)   # the board seen from every square
        h = self.be_ln(F.gelu(self.be_in(torch.cat([oh, p.to(oh.dtype)], -1))))
        h = h * self.be_mult + self.sq
        return self.be_ln2(h + self.be_alpha * self.be_ffn(h))

    def trunk(self, t):
        h = self.embed(t)
        if self.mg is None and not self.value_residual:
            for b in self.blocks:
                h = b(h, self.smol_gen)
            return self.norm(h)   # [B, 32, dim]
        B = t.shape[0]
        if self.mg is not None:
            ch = move_graph_channels(t, self.mg_n1, self.mg_n2, self.mg_p1, self.mg_p2)   # [B, C, 32, 32]
            ch = ch.flatten(2).transpose(1, 2).to(h.dtype)                                 # [B, 1024, C]
        v1 = None
        for i, b in enumerate(self.blocks):
            eb = self.mg[i](ch).transpose(1, 2).reshape(B, -1, 32, 32) if self.mg is not None else None
            if self.value_residual:
                h, v = b(h, self.smol_gen, eb, v1)
                v1 = v if v1 is None else v1
            else:
                h = b(h, self.smol_gen, eb)
        return self.norm(h)

    def value_logits(self, h):
        """[B, N] bucket logits of the categorical value head (--value-bins)"""
        return self.val(h if self.value_head == "flat" else h.mean(1))

    def bins_to_logit(self, z):
        p = (z.float().softmax(-1) * self.vcent).sum(-1).clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)

    def value(self, h):
        if self.val is None:
            return None
        if self.value_bins:
            return self.bins_to_logit(self.value_logits(h))
        return self.val(h if self.value_head == "flat" else h.mean(1)).view(-1)

    def policy(self, h):
        if self.head == "ft":
            if self.pe is not None:
                h = self.pe(h)
            return torch.einsum("bfd,btd->bft", self.pq(h), self.pk(h)).flatten(1) * self.scale   # [B, 1024]
        return self.pol(h).flatten(1)   # [B, 128] (4 * sq + dir)

    def move_scores(self, h):
        """[B, 1024] score logits per from-to pair (None without the head)"""
        if self.mv is None:
            return None
        pair = torch.einsum("bfd,btd->bft", self.mv["q"](h), self.mv["k"](h)).flatten(1) * self.mv_scale
        return self.mv["base"](h.mean(1)) + pair

    def forward(self, t):
        h = self.trunk(t)
        return self.policy(h), self.value(h)   # value: [B] or None (--policy-only)

    def forward_bins(self, t):
        """policy logits, value logit and the bucket logits (categorical value head)"""
        h = self.trunk(t)
        z = self.value_logits(h)
        return self.policy(h), self.bins_to_logit(z), z

    def forward_all(self, t):
        h = self.trunk(t)
        return self.policy(h), self.value(h), self.move_scores(h)


def policy_terms(logits, q, m):
    """soft-label CE (training loss) and the policy metrics of train_policy.py (rows with >= 2 moves)"""
    keep = m.sum(1) >= 2
    logits, q, m = logits[keep].float(), q[keep], m[keep]
    log_p = F.log_softmax(logits.masked_fill(~m, E.NEG), 1)
    target = torch.softmax(q.masked_fill(~m, E.NEG) / TEMPERATURE, 1)
    ce = -(target * log_p).sum(1)
    qm = q.clamp(-500, 500).masked_fill(~m, E.NEG)
    best = qm.max(1).values
    pred = logits.masked_fill(~m, E.NEG).argmax(1)
    regret = best - qm.gather(1, pred[:, None]).squeeze(1)
    return ce, regret


def _newton_schulz5(g, steps=5):
    """Muon's orthogonalisation (quintic Newton-Schulz, bf16) plus two cubic refinement steps, as in the SOAP-Muon code"""
    x = g.bfloat16()
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        m = x @ x.t()
        x = a * x + (b * m + c * m @ m) @ x
    for _ in range(2):
        x = 1.5 * x - 0.5 * (x @ x.t()) @ x
    return (x.t() if tr else x).float()


class SoapMuon(torch.optim.Optimizer):
    """SOAP and SOAP-Muon for the weight matrices inside the blocks.
    soap (Vyas et al. 2024, "SOAP: improving and stabilizing Shampoo using Adam"): eigenbases QL, QR of the gradient
    statistics G G^T and G^T G (EMA shampoo_beta), Adam run in the rotated basis QL^T G QR, the update rotated back;
    the bases are refreshed every `freq` steps by one QR power step (columns ordered by the current eigenvalue
    estimates, the second moments permuted with them). Plain Adam magnitude with bias correction (as the paper).
    soap_muon (Vyas, Zhao, Morwani, Kwun, Kakade: "Improving SOAP using iterative whitening and Muon", code
    github.com/nikhilvyas/SOAP_Muon, nanogpt_optimizer.py): the eigenbasis only on the smaller side (square: the input
    side), Adam in that basis, then Muon's orthogonalisation, an elementwise square root (sign(x) sqrt|x|, their fix
    for instabilities), back to the original basis. Deviation from the code: the update is scaled to RMS `rms`
    (Moonshot's matching, as our Muon) without the bias-correction factor (meaningless after a normalisation), so
    lr / weight decay mean the same as for our Muon. In both the first step only collects statistics."""

    def __init__(self, params, mode="soap_muon", lr=1e-3, betas=None, shampoo_beta=None, eps=None, weight_decay=0.0,
                 freq=10, ns_steps=5, rms=0.2):
        assert mode in ("soap", "soap_muon")
        sm = mode == "soap_muon"
        super().__init__(params, dict(mode=mode, lr=lr, betas=betas or ((0.95, 0.98) if sm else (0.95, 0.95)),
                                      shampoo_beta=shampoo_beta or (0.98 if sm else 0.95),
                                      eps=eps or (1e-12 if sm else 1e-8), weight_decay=weight_decay, freq=freq,
                                      ns_steps=ns_steps, rms=rms))

    @staticmethod
    def _eig(gg):
        return torch.flip(torch.linalg.eigh(gg + 1e-30 * torch.eye(gg.shape[0], device=gg.device))[1], [1])

    @staticmethod
    def _refresh(q, gg):   # order by the eigenvalue estimates, one QR power step; returns the new basis and the order
        order = torch.argsort((q.t() @ gg @ q).diagonal(), descending=True)
        return torch.linalg.qr(gg @ q[:, order])[0], order

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            b1, b2 = gr["betas"]
            sb = 1 - gr["shampoo_beta"]
            sm = gr["mode"] == "soap_muon"
            for p in gr["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if not st:
                    left = (g.shape[0] <= g.shape[1]) if not sm else (g.shape[0] < g.shape[1])
                    st["use_l"] = (not sm) or left       # soap: both sides; soap_muon: the smaller side only
                    st["use_r"] = (not sm) or not left
                    st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                    st["t"] = 0
                    if st["use_l"]:
                        st["gl"] = (g @ g.t()) * sb
                        st["ql"] = self._eig(st["gl"])
                    if st["use_r"]:
                        st["gr"] = (g.t() @ g) * sb
                        st["qr"] = self._eig(st["gr"])
                    continue
                ul, ur = st["use_l"], st["use_r"]

                def proj(x):
                    if ul:
                        x = st["ql"].t() @ x
                    return x @ st["qr"] if ur else x

                def back(x):
                    if ul:
                        x = st["ql"] @ x
                    return x @ st["qr"].t() if ur else x

                st["t"] += 1
                t = st["t"]
                st["m"].lerp_(g, 1 - b1)
                gp = proj(g)
                st["v"].mul_(b2).addcmul_(gp, gp, value=1 - b2)
                n = proj(st["m"]) / (st["v"].sqrt() + gr["eps"])
                if sm:
                    n = _newton_schulz5(n, gr["ns_steps"])
                    n = n.sign() * n.abs().sqrt()
                    n = n * (gr["rms"] / (n.square().mean().sqrt() + 1e-12))
                    step = gr["lr"]
                else:
                    step = gr["lr"] * math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
                n = back(n)
                if gr["weight_decay"]:
                    p.mul_(1 - gr["lr"] * gr["weight_decay"])
                p.add_(n.to(p.dtype), alpha=-step)
                if ul:
                    st["gl"].lerp_(g @ g.t(), sb)
                if ur:
                    st["gr"].lerp_(g.t() @ g, sb)
                if t % gr["freq"] == 0:
                    if ul:
                        st["ql"], o = self._refresh(st["ql"], st["gl"])
                        st["v"] = st["v"][o]
                    if ur:
                        st["qr"], o = self._refresh(st["qr"], st["gr"])
                        st["v"] = st["v"][:, o]


class MultiOpt:
    """several optimizers driven as one (Muon + AdamW): lr schedule over all groups, one zero_grad / step"""

    def __init__(self, opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return {"multi": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd):
        for o, d in zip(self.opts, sd["multi"]):
            o.load_state_dict(d)


def policy_ce_masked(logits, q, m):
    """training loss without boolean indexing (fixed shapes for CUDA graphs): per-row soft-label CE and the row
    weight (1 for rows with >= 2 moves, else 0); sum(ce * w) / sum(w) = policy_terms(...)[0].mean()"""
    w = (m.sum(1) >= 2).float()
    log_p = F.log_softmax(logits.float().masked_fill(~m, E.NEG), 1)
    if POLICY_CLAMP:    # --policy-clamp: scores clamped before the training target (validation unchanged)
        q = q.clamp(-POLICY_CLAMP, POLICY_CLAMP)
    target = torch.softmax(q.masked_fill(~m, E.NEG) / LABEL_TEMP, 1)
    return -(target * log_p).sum(1) * w, w


def soft_ce_masked(logits, tprob, m):
    """distillation: per-row cross-entropy of the legal moves against the teacher's move probabilities; rows with
    fewer than 2 moves count 0, as in policy_ce_masked"""
    w = (m.sum(1) >= 2).float()
    log_p = F.log_softmax(logits.float().masked_fill(~m, E.NEG), 1)
    return -(tprob * log_p.masked_fill(~m, 0.0)).sum(1) * w


TOPK = (2, 3, 5)


def topk_hits(logits, q, m):
    """rows with >= 2 moves: for k in TOPK, 1 if one of the net's k highest-ranked legal moves is within TIE_TOL of
    the label's best move (top-k accuracy, ties counted as in "top1 tie10"); positions with fewer than k legal moves
    count as hits"""
    keep = m.sum(1) >= 2
    logits, q, m = logits[keep].float(), q[keep], m[keep]
    qm = q.clamp(-500, 500).masked_fill(~m, E.NEG)
    good = (qm >= qm.max(1, keepdim=True).values - TIE_TOL) & m
    order = logits.masked_fill(~m, E.NEG).argsort(1, descending=True)
    good_sorted = good.gather(1, order)
    return {k: good_sorted[:, :k].any(1).float() for k in TOPK}


def value_target(ev, clamp=500):
    """win probability of a label; clamp 0 = the stored value (database / no-move results up to +-13000)"""
    return torch.sigmoid((ev.clamp(-clamp, clamp) if clamp else ev.float()) / EVAL_SCALE)


def value_terms(vlogit, ev, clamp=500):
    """squared error of the win probabilities (the NNUE value net's loss; the reported "value loss", always
    with the labels clamped to +-500 as for the NNUE: comparable over all runs)"""
    return (torch.sigmoid(vlogit.float()) - value_target(ev, clamp)).pow(2)


def value_ce(vlogit, ev, clamp=500):
    """cross-entropy of the same two win probabilities (training only, --value-loss ce); its gradient at the
    logit is p - target, the mse's is 2 (p - target) p (1 - p)"""
    return F.binary_cross_entropy_with_logits(vlogit.float(), value_target(ev, clamp), reduction="none")


def hl_gauss_ce(z, ev, clamp, sigma):
    """categorical value loss (HL-Gauss, Imani & White 2018; Farebrother et al. 2024): the target is a Gaussian of
    standard deviation sigma bucket widths around the label's win probability, integrated over the N buckets of
    [0, 1] (renormalised to the mass inside); cross-entropy against the bucket logits z [B, N]"""
    n = z.shape[-1]
    mu = value_target(ev, clamp).float()[:, None]
    edges = torch.arange(n + 1, device=z.device, dtype=torch.float32) / n
    cdf = torch.special.ndtr((edges[None, :] - mu) / (sigma / n))
    t = cdf[:, 1:] - cdf[:, :-1]
    t = t / t.sum(-1, keepdim=True).clamp(min=1e-12)
    return -(t * F.log_softmax(z.float(), -1)).sum(-1)


MV_PRIOR = EVAL_SCALE / TEMPERATURE   # score logits (score / 127) -> policy logits (score / 20, the soft label's scale)


def move_value_loss(z, q, m, kind, clamp=0):
    """move-score head: per-row loss (mean over the row's legal moves) and the row weight (1 for rows with >= 2
    moves, as the policy CE). ce: cross-entropy of the win probabilities sigmoid(z) and sigmoid(score / 127)
    (the value loss "ce", per move; clamp as --value-clamp); score: Huber loss (linear from 127 points) of z
    against score / 127 with the score clamped to +-500 (linear in the score, like regret)"""
    w = (m.sum(1) >= 2).float()
    z = z.float()
    if kind == "ce":
        per = F.binary_cross_entropy_with_logits(z, value_target(q, clamp), reduction="none")
    else:
        per = F.smooth_l1_loss(z, q.clamp(-500, 500) / EVAL_SCALE, beta=1.0, reduction="none")
    return (per * m).sum(1) / m.sum(1).clamp(min=1) * w, w


def head_rows(pl_, mz):
    """validation rows of a net with a move-score head: the moves ranked by the scores alone (as policy logits:
    score / 20, so "policy CE" is that of the prior the scores imply) and by both heads together"""
    if mz is None:
        return {}
    sp = mz.float() * MV_PRIOR
    return {"move scores": sp, "both heads": pl_.float() + sp}


def load_refs(dev, value=True):
    """the embedded nets as QAT models (engine arithmetic): value 4B SWA, policy ft8 1B40 EMA"""
    refs = {}
    try:
        if not value:
            raise RuntimeError("policy-only run")
        ck = torch.load(VALUE_REF, map_location="cpu", weights_only=False)
        v = E.ValueNetwork(run_name="ref", l1=2048, num_buckets=128, residual=True, res_buckets=8)
        v.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            for p, a in zip(v.parameters(), ck["averages"]["swa"]):
                p.copy_(a)
        v.ft8 = True; v.qat = True
        refs["value"] = v.to(dev).eval()
    except Exception as e:   # noqa: BLE001
        print(f"no value reference: {e}", flush=True)
    try:
        ck = torch.load(POLICY_REF, map_location="cpu", weights_only=False)
        p_ = E.PolicyNetwork(run_name="ref", l1=1024, label_mode="soft", temperature=20.0, num_buckets=128)
        p_.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            for p, a in zip(p_.parameters(), ck["averages"]["ema"]):
                p.copy_(a)
        p_.ft8 = True; p_.qat = True
        refs["policy"] = p_.to(dev).eval()
    except Exception as e:   # noqa: BLE001
        print(f"no policy reference: {e}", flush=True)
    return refs


class CpuBatches:
    """synchronous loader for CPU runs (smoke tests): fill_compact + expand_compact"""

    def __init__(self, path, batch, limit, shuffle, one_pass, value_clamp=500, ds=None):
        self.ds = ds or E.PolicyBatchDataSet(batch, 1_000_000 if shuffle else 100_000, path, shuffle=shuffle,
                                             one_pass=one_pass, rotate=shuffle, limit=limit, value_clamp=value_clamp)
        self.B = batch

    def __len__(self):
        return len(self.ds)

    def __iter__(self):
        iter(self.ds)
        B, cap = self.B, self.B * 64
        slot = {"pos": torch.empty(B * 3, dtype=torch.int64), "evals": torch.empty(B), "buckets": torch.empty(B, dtype=torch.int64),
                "child_row": torch.empty(cap, dtype=torch.int64), "child_enc": torch.empty(cap, dtype=torch.int64),
                "child_score": torch.empty(cap)}
        while True:
            try:
                n = self.ds.fill_compact_into(slot)
            except StopIteration:
                return
            x, q, m = E.expand_compact(slot["pos"], slot["child_row"][:n], slot["child_enc"][:n], slot["child_score"][:n], B)
            yield slot["evals"].clone().view(B, 1), slot["buckets"].clone().view(B, 1), x, q, m


class CaptureBatches:
    """CAP1 file (scripts/capture_data.py) -> (root values, tokens, scores [B, 1024], mask [B, 1024], material taken
    [B, 1024]); training: random batches forever, validation: one pass in file order"""

    def __init__(self, path, batch, train, dev, seed=1):
        sys.path.insert(0, os.path.join(HERE, "scripts"))
        import capture_data as CD   # noqa: E402
        self.d = CD.open_cap1(path)            # memory map: the batches are decoded from the file (3.8 GB for 59M)
        self.maxc = CD.MAXC
        self.n_pos, self.B, self.train, self.dev = len(self.d), batch, train, dev
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (self.n_pos + self.B - 1) // self.B

    def batch(self, sel):
        return self._to_dev(self._cpu_batch(sel))

    def _to_dev(self, b):
        nb = b[0].is_pinned()
        return tuple(t.to(self.dev, non_blocking=nb) for t in b)

    def _cpu_batch(self, sel, pin=False):
        sel = np.sort(np.asarray(sel))            # sorted: cheaper page access; the order within a batch is irrelevant
        r = np.array(self.d[sel])                 # B records in RAM
        B = len(sel)
        n = torch.from_numpy(r["n"].astype(np.int64))
        valid = torch.arange(self.maxc)[None, :] < n[:, None]
        c = r["c"]
        idx = torch.from_numpy(c["frm"].astype(np.int64) * 32 + c["to"].astype(np.int64))
        score = torch.from_numpy(c["score"].astype(np.float32))
        taken = torch.from_numpy(c["taken"].astype(np.float32))
        mat_c = (taken % 16) + 1.5 * torch.div(taken, 16, rounding_mode="floor")
        rows = torch.arange(B)[:, None].expand_as(idx)
        q = torch.zeros(B, 1024); m = torch.zeros(B, 1024, dtype=torch.bool); mat = torch.zeros(B, 1024)
        q[rows[valid], idx[valid]] = score[valid]
        m[rows[valid], idx[valid]] = True
        mat[rows[valid], idx[valid]] = mat_c[valid]
        wp, bp, k = (torch.from_numpy(r[f].astype(np.int64)) for f in ("wp", "bp", "k"))
        out = (torch.from_numpy(r["root"].astype(np.float32)), tokens_from_bitboards(wp, bp, k), q, m, mat)
        return tuple(t.pin_memory() for t in out) if pin else out

    def _draw(self, B):
        return torch.randint(0, self.n_pos, (B,), generator=self.gen).numpy()

    def start_prefetch(self, B, depth=4):
        """a background thread decodes the next random training batches (CPU only, pinned memory); sample()
        takes them in order, so the rows are the same as without prefetching"""
        import queue
        import threading
        self.pf_B, self.pf_q, self.pf_stop = B, queue.Queue(maxsize=depth), threading.Event()

        def work():
            while not self.pf_stop.is_set():
                b = self._cpu_batch(self._draw(B), pin=self.dev != "cpu")
                while not self.pf_stop.is_set():
                    try:
                        self.pf_q.put(b, timeout=0.2)
                        break
                    except queue.Full:
                        pass
        self.pf_thread = threading.Thread(target=work, daemon=True)
        self.pf_thread.start()

    def close(self):
        if getattr(self, "pf_thread", None) is not None:
            self.pf_stop.set()
            self.pf_thread.join()
            self.pf_thread = None

    def sample(self, B):
        if getattr(self, "pf_q", None) is not None and B == self.pf_B:
            return self._to_dev(self.pf_q.get())
        return self.batch(self._draw(B))

    def __iter__(self):
        for s in range(0, self.n_pos, self.B):
            yield self.batch(np.arange(s, min(s + self.B, self.n_pos)))


def make_loader(path, batch, limit, train, dev, value_clamp=500, ds=None):
    """ds: a ready data set in place of the file (E.ChunkedPolicyDataSet for --train-chunks)"""
    if dev == "cpu":
        return CpuBatches(path, batch, limit, shuffle=train, one_pass=not train, value_clamp=value_clamp, ds=ds)
    ds = ds or E.PolicyBatchDataSet(batch, 5_000_000 if train else 500_000, path, shuffle=train, one_pass=not train,
                                    rotate=train, limit=limit, value_clamp=value_clamp)
    return E.ThreadedBatchLoader(ds, depth=4, device=dev, compact=True, kind="policy")


@torch.no_grad()
def evaluate(model, loader, dev, refs, max_batches=0, amp=True):
    """value loss (all / 9+ pieces), policy CE / regret / tie10 / blunder for the transformer and the references"""
    model.eval()
    acc = {}

    def add(name, key, t):
        s = acc.setdefault(name, {})
        a, n = s.get(key, (0.0, 0))
        s[key] = (a + float(t.double().sum()), n + t.numel())

    for i, (ev, bk, x, q, m) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        ev = ev.view(-1)
        nine, ten = x.sum(1) >= 9, x.sum(1) >= 10
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev != "cpu"):
            if model.mv is None:
                (pl_, vl), mz = model(tokens_from_inputs(x)), None
            else:
                pl_, vl, mz = model.forward_all(tokens_from_inputs(x))
        ft = model.head == "ft"
        outs = {"transformer": (pl_.float(), vl.float() if vl is not None else None)}
        outs.update({name: (lg, None) for name, lg in head_rows(pl_, mz).items()})
        if refs:
            blocks = E.bucket_blocks_gpu(bk, 128)
            pr = refs["policy"].forward(x, bk, blocks).float() if "policy" in refs else None
            if pr is not None and ft:
                pr = enc_to_ft(pr, E.NEG)
            outs["embedded NNUE"] = (pr, refs["value"].forward(x, bk, blocks).view(-1).float() if "value" in refs else None)
        if ft:   # quiet targets in the from-to layout
            q, m = enc_to_ft(q, 0.0), enc_to_ft(m, False)
        for name, (plog, vlog) in outs.items():
            if vlog is not None:
                se = value_terms(vlog, ev)
                add(name, "value loss", se)
                add(name, "value loss 9+", se[nine])
                add(name, "value loss 10+", se[ten])
            if plog is not None:
                ce, regret = policy_terms(plog, q, m)
                add(name, "policy CE", ce)
                add(name, "regret", regret)
                add(name, "top1 tie10", (regret <= TIE_TOL).float())
                for k, hit in topk_hits(plog, q, m).items():
                    add(name, f"top{k} tie10", hit)
                add(name, "blunder", (regret > BLUNDER).float())
    model.train()
    return {name: {k: a / n for k, (a, n) in s.items() if n} for name, s in acc.items()}


@torch.no_grad()
def evaluate_captures(model, caps, dev, amp=True):
    """capture validation: CE / regret / top1 / blunder of the transformer and of "take the most material" (a
    random pick among the moves that take the most, kings 1.5: its expected regret), value loss"""
    model.eval()
    acc = {}

    def add(name, key, t):
        s = acc.setdefault(name, {})
        a, n = s.get(key, (0.0, 0))
        s[key] = (a + float(t.double().sum()), n + t.numel())

    for root, t, q, m, mat in caps:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev != "cpu"):
            if model.mv is None:
                (pl_, vl), mz = model(t), None
            else:
                pl_, vl, mz = model.forward_all(t)
        for name, lg in {"transformer": pl_.float(), **head_rows(pl_, mz)}.items():
            ce, regret = policy_terms(lg, q, m)
            add(name, "policy CE", ce)
            add(name, "regret", regret)
            add(name, "top1 tie10", (regret <= TIE_TOL).float())
            for k, hit in topk_hits(lg, q, m).items():
                add(name, f"top{k} tie10", hit)
            add(name, "blunder", (regret > BLUNDER).float())
        if vl is not None:
            add("transformer", "value loss", value_terms(vl.float(), root))
        qm = q.clamp(-500, 500).masked_fill(~m, E.NEG)
        best = qm.max(1).values
        mm = mat.masked_fill(~m, -1.0)
        greedy = (mm == mm.max(1, keepdim=True).values) & m
        g = (q.clamp(-500, 500) * greedy).sum(1) / greedy.sum(1)
        r = best - g
        add("most material", "regret", r)
        add("most material", "top1 tie10", (r <= TIE_TOL).float())
        add("most material", "blunder", (r > BLUNDER).float())
    model.train()
    return {name: {k: a / n for k, (a, n) in s.items() if n} for name, s in acc.items()}


def fmt(res):
    keys = ["value loss", "value loss 9+", "value loss 10+", "policy CE", "regret", "top1 tie10"] + \
        [f"top{k} tie10" for k in TOPK] + ["blunder"]
    lines = ["  " + f"{'':16s}" + "".join(f"{k:>15s}" for k in keys)]
    for name, s in res.items():
        lines.append("  " + f"{name:16s}" + "".join(f"{s[k]:15.6f}" if k in s else f"{'-':>15s}" for k in keys))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", "--run-name", dest="run", required=True,
                    help="run name (--run-name under torch.distributed.run, whose parser takes --run for its own)")
    ap.add_argument("--train", default="/home/leaguerobin/DarkHorse/TrainingData/train.children.samples")
    ap.add_argument("--val", default=os.path.join(HERE, "../TrainingData/new.val.children.samples"))
    ap.add_argument("--positions", type=int, default=None, help="training positions per epoch (first N of the shuffled "
                    "file; default 300,000,000, with --train-chunks: all chunks)")
    ap.add_argument("--train-chunks", default="", help="folder of chunk files data.cN.dhz / data.cN.children.samples read "
                    "in order (instead of --train)")
    ap.add_argument("--chunk-first", type=int, default=1, help="number of the first chunk")
    ap.add_argument("--chunk-count", type=int, default=0, help="chunks per pass (0: all present at the start)")
    ap.add_argument("--chunk-wait", action="store_true", help="wait for chunks that are not there yet")
    ap.add_argument("--chunk-scratch", default="", help="folder for the unpacked copy of the chunk being read")
    ap.add_argument("--chunk-reshuffle", action="store_true", help="every pass after the first reads the chunks in "
                    "its own random order (fixed per pass; the first pass stays in file order)")
    ap.add_argument("--movegen", default="", help="movegen binary for unpacking .dhz chunks")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--init", choices=["torch", "scaled"], default="torch",
                    help="torch: PyTorch default init; scaled: GPT-2 style, block outputs scaled by depth")
    ap.add_argument("--seed", type=int, default=1, help="seed of the initialisation")
    ap.add_argument("--sdpa", choices=["auto", "flash", "efficient", "cudnn"], default="auto",
                    help="attention kernel (auto = PyTorch's choice, flash on current GPUs); with 32 tokens the memory-efficient "
                         "kernel is faster (5090, 16 x 512: 1.50 vs 2.13 ms per layer forward + backward)")
    ap.add_argument("--compile-mode", choices=["default", "max-autotune"], default="default",
                    help="max-autotune: torch.compile benchmarks several GEMM kernels per shape and keeps the fastest "
                         "(longer start, needs a GPU with many SMs; CUDA graphs as set below)")
    ap.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false",
                    help="without CUDA graphs (default on a GPU: forward + loss + backward of a training step compiled "
                         "with torch.compile mode reduce-overhead; same arithmetic up to rounding, ~9 %% faster on a 3060 Ti)")
    ap.add_argument("--no-prefetch", action="store_true", help="capture batches decoded in the training loop "
                    "instead of a background thread (same rows either way)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (gradient accumulation, same update, less GPU memory)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--optimizer", choices=["adamw", "muon", "soap", "soap_muon"], default="soap",
                    help="soap (default since 2026-12-18, owner): SOAP (class SoapMuon) for the block matrices, AdamW "
                         "for the rest; muon: Muon (Moonshot RMS matching, same lr) for the block matrices, AdamW for "
                         "the rest; soap_muon: SOAP-Muon; adamw: AdamW for everything (the default before 2026-12-17)")
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine",
                    help="cosine: from the peak down to 1 %% over the run; wsd (warmup-stable-decay): the peak until the "
                         "decay, then down to 1 %% over --decay-frac of the run (shape --decay-shape)")
    ap.add_argument("--decay-frac", type=float, default=0.2, help="wsd: share of the run used for the decay")
    ap.add_argument("--decay-shape", choices=["sqrt", "linear"], default="sqrt",
                    help="wsd decay: sqrt = 1 - sqrt(x) (fast at first, then slow), linear = 1 - x")
    ap.add_argument("--decay-start", type=int, default=0,
                    help="wsd: the decay starts at this step and takes --decay-steps steps (overrides --decay-frac); "
                         "for a decay branch off a checkpoint of a running wsd run: copy its last.pt into a new run, "
                         "--resume --decay-start STEP --decay-steps N --stop-after STEP+N")
    ap.add_argument("--decay-steps", type=int, default=0, help="wsd: length of the decay with --decay-start")
    ap.add_argument("--fp8", default="", choices=["", "rowwise", "tensorwise"],
                    help="FP8 training of the large block products (torchao recipe; needs an RTX 40 / 50 GPU and "
                         "pip install torchao)")
    ap.add_argument("--value-weight", type=float, default=50.0, help="policy CE + this x value loss (Lc0's balance: "
                    "4 for mse, 1 for ce; 50 makes the value gradient ~13x the policy's)")
    ap.add_argument("--value-clamp", type=int, default=0,
                    help="training value target sigmoid(clamp(label) / 127); 0 = no clamp (database and no-move "
                         "results up to +-13000 become ~1; default, 2026-12-12). 500 = the NNUE value nets' range. Validation always "
                         "reports the loss with 500 (comparable)")
    ap.add_argument("--value-loss", choices=["mse", "ce"], default="mse",
                    help="mse: squared error of the win probabilities (NNUE loss); ce: their cross-entropy (Lc0 style)")
    ap.add_argument("--eval-every", type=int, default=10000, help="steps between validations / checkpoints")
    ap.add_argument("--eval-batches", type=int, default=0, help="validation batches per check (0 = whole set)")
    ap.add_argument("--eval-batch-size", type=int, default=0,
                    help="positions per validation batch (default: --batch-size). Smaller = less GPU memory, the same\n                         positions: --eval-batches counts batches of --batch-size")
    lc = os.path.join(HERE, "../TrainingData/labelcheck")
    ap.add_argument("--extra-val", nargs="*", default=[f"2.5k labels={lc}/B_x1.val", f"50k labels={lc}/R_x20.val"],
                    help="NAME=FILE value sets evaluated at every validation (label check: the same 1M positions "
                         "labelled with 2.5k nodes = the training labels' quality, and with 50k nodes = near truth)")
    ap.add_argument("--policy-only", action="store_true", help="no value head (policy loss and metrics only)")
    ap.add_argument("--value-head", choices=["mean", "flat"], default="mean",
                    help="mean: mean over the tokens -> MLP; flat: every token -> 32 numbers, all 1024 -> MLP")
    ap.add_argument("--init-from", default="", help="checkpoint (last.pt) whose weights the net starts from; parts "
                    "the checkpoint does not have (a value head) start fresh")
    ap.add_argument("--freeze-trunk", action="store_true", help="train the value head alone (with --init-from)")
    ap.add_argument("--head", choices=["ft", "enc"], default="ft",
                    help="ft: 32 x 32 from-to policy (captures possible); enc: the old 128-code head (quiet only)")
    ap.add_argument("--head-dim", type=int, default=64, help="query / key width of the from-to head")
    ap.add_argument("--move-value", choices=["off", "ce", "score"], default="off",
                    help="move-score head next to the policy head: a predicted score for every from-to pair, "
                         "trained on every legal move's label score. ce: cross-entropy of the win probabilities "
                         "(sigmoid(score / 127)); score: Huber loss on score / 127 (clamped to +-500). Validation "
                         "adds the rows 'move scores' (moves ranked by the scores) and 'both heads'")
    ap.add_argument("--move-value-dim", type=int, default=64, help="query / key width of the move-score head")
    ap.add_argument("--move-value-weight", type=float, default=1.0, help="weight of the move-score loss")
    ap.add_argument("--policy-weight", type=float, default=1.0,
                    help="weight of the policy CE (0 with --move-value: the scores replace the policy target)")
    ap.add_argument("--smolgen", action="store_true", help="Lc0's smolgen: position-dependent attention biases")
    ap.add_argument("--soap-freq", type=int, default=20,
                    help="soap / soap_muon: eigenbasis refresh every N steps (default 20 since 2026-12-18: as good as "
                         "10 after 18,000 steps, 10 %% faster)")
    ap.add_argument("--label-temp", type=float, default=20.0,
                    help="temperature of the soft policy label in the TRAINING loss only (validation CE stays at 20)")
    ap.add_argument("--qk-norm", action="store_true", help="RMS-normalise queries and keys per head (QK-Norm)")
    ap.add_argument("--canon", choices=["", "a", "c", "ac"], default="",
                    help="board neighbour mixing (Canon layers on the board): before the attention (a) and / or the "
                         "feed-forward layer (c)")
    ap.add_argument("--policy-clamp", type=float, default=500.0,
                    help="clamp the move scores to +-C before the policy training target is formed (default 500, "
                         "2026-12-19; 0 = off; the relabelled data scores proven database results as +-10,2xx); "
                         "validation unchanged")
    ap.add_argument("--no-fused-mix", action="store_true",
                    help="--canon: the plain PyTorch LayerNorm + mixing instead of the fused Triton op (fused_mix.py)")
    ap.add_argument("--softpick", action="store_true", help="softpick instead of the softmax in the attention")
    ap.add_argument("--value-residual", action="store_true",
                    help="value residual: every block's attention values mixed with the first block's (learned share)")
    ap.add_argument("--ffn", choices=["gelu", "swiglu", "glu", "relu2"], default="gelu",
                    help="feed-forward layer: gelu (dim -> 4 dim -> dim), or gated with about the same weights: "
                         "swiglu = silu(a) * b, glu = a * sigmoid(b), [a | b] = the first layer's two halves")
    ap.add_argument("--move-graph", action="store_true",
                    help="attention bias from the board's move graph: per layer and head a learned weight for each of "
                         "14 relation channels (step / jump / capture possible i -> j for both sides, transposed, and "
                         "the fixed diagonal geometry); off = the net as before")
    ap.add_argument("--attn-gate", choices=["off", "head", "elem"], default="off",
                    help="gated attention: attention output x sigmoid(linear(normed input)), one gate per channel "
                         "(elem, dim x dim weights per layer) or per head (head); off = the net as before")
    ap.add_argument("--value-bins", type=int, default=0, help="categorical value head: N win-probability buckets, "
                    "HL-Gauss loss (replaces --value-loss; 0 = the plain head)")
    ap.add_argument("--value-sigma", type=float, default=0.75, help="HL-Gauss target width in bucket widths")
    ap.add_argument("--ff-hidden", type=int, default=0, help="hidden width of the feed-forward layer (0: 4 dim for "
                    "gelu, 2/3 of that rounded down to a multiple of 32 for the gated kinds)")
    ap.add_argument("--board-embed", type=int, default=0, help="Lc0's board-wide input embedding: numbers per square "
                    "computed from the whole board by one dense layer (0 = off: token + square embedding)")
    ap.add_argument("--board-embed-ff", type=int, default=0, help="hidden width of the embedding's feed-forward layer "
                    "(0 = dim)")
    ap.add_argument("--smolgen-channels", type=int, default=16, help="smolgen: numbers per square after compression")
    ap.add_argument("--smolgen-hidden", type=int, default=128, help="smolgen: width of the position summary")
    ap.add_argument("--smolgen-gen", type=int, default=128, help="smolgen: vector per head fed to the shared generator")
    ap.add_argument("--pol-embed", type=int, default=0, help="Lc0's policy embedding: a dense layer of this width + "
                    "activation per square before the query / key projections (0 = none)")
    ap.add_argument("--captures", default="", help="CAP1 training file (scripts/capture_data.py), mixed into every batch")
    ap.add_argument("--captures-val", default="", help="CAP1 validation file (capture metrics at every validation)")
    ap.add_argument("--mix", default="", help="a second quiet POL1 file (e.g. the full-board 19+ positions) mixed into "
                                          "every batch as extra rows, shuffled, repeated when used up")
    ap.add_argument("--mix-frac", type=float, default=0.01,
                    help="--mix rows per quiet row in a batch (0.01: 10M positions over a 1B pass = one use each)")
    ap.add_argument("--capture-frac", type=float, default=0.072,
                    help="capture rows per quiet row in a batch (0.072 = the share measured in self-play: positions "
                         "with >= 2 legal captures per quiet sampled position)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-refs", action="store_true", help="skip the embedded-net comparison")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this many steps WITHOUT shortening the "
                    "schedule (the first N steps of the full run, e.g. learning-rate tests before a second pass)")
    ap.add_argument("--int8-qat", default="", metavar="RECIPE",
                    help="quantisation-aware training for int8 inference, with --init-from: the four products of "
                         "every block round their operands as the int8 kernels would (straight-through gradients); "
                         "RECIPE as in scripts/tf_int8_study.py without the name, e.g. "
                         "rng=omse,ff2.a=u8,ff2.off=min,alpha=0.8,qkv.off=mean,ff1.off=mean,proj.off=mean; its "
                         "scales are fitted once to the starting net and stay fixed (checkpoint key int8_q)")
    ap.add_argument("--avg", action="store_true", help="weight averaging as in train_value.py: an EMA of the weights "
                    "(--ema-half) and their plain average over the last part of the run (SWA, --swa-start); both are "
                    "validated next to the trained weights (rows transformer-ema / -swa) and written as ema.pt / "
                    "swa.pt beside last.pt (same format: export_transformer.py takes them). Off: nothing changes")
    ap.add_argument("--ema-half", type=int, default=5000, help="--avg: EMA half-life in steps")
    ap.add_argument("--swa-start", type=float, default=0.8, help="--avg: SWA averages from this fraction of all "
                    "steps on (0.8 = the last 20 %%)")
    ap.add_argument("--teacher", default="", metavar="CKPT",
                    help="distillation: a trained net (train_transformer.py checkpoint, from-to head, same --value-bins) "
                         "computes its policy and value distribution for every training batch; the targets become "
                         "(1 - w) x label + w x teacher (--kd-policy, --kd-value). Off: nothing changes")
    ap.add_argument("--teacher-policy", default="", metavar="CKPT",
                    help="--teacher: take the policy from this second net instead (from-to head, any value head); the value "
                         "stays with --teacher")
    ap.add_argument("--kd-policy", type=float, default=0.5, help="--teacher: its share w of the policy target")
    ap.add_argument("--kd-value", type=float, default=0.5, help="--teacher: its share w of the value target")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-minutes", type=float, default=0.0, help="also write the checkpoint every this many "
                    "minutes, without a validation (interruptible machines: an interruption then costs at most "
                    "that much; 0 = only at the validations). SIGTERM always writes one and ends the run")
    ap.add_argument("--no-tb", action="store_true", help="no TensorBoard log (default: lightning_logs/<run>_tf/version_N)")
    a = ap.parse_args()
    if a.no_fused_mix:
        global FUSED_MIX
        FUSED_MIX = False
    globals()["LABEL_TEMP"] = a.label_temp   # read by policy_ce_masked (the training loss)
    globals()["POLICY_CLAMP"] = a.policy_clamp

    dev = a.device
    # Several GPUs: started as  python -m torch.distributed.run --nproc_per_node N train_transformer.py ...
    # (scripts/spot_train.sh: SPOT_GPUS=N). One process per GPU; process 0 (the lead) reads the data, validates,
    # logs and writes the checkpoints, and sends every batch to the others; each process computes the gradient of
    # its rows (every N-th row) with the loss scaled as for the whole batch, the gradients are summed over the
    # processes and every process takes the same optimiser step: the update of one GPU on the whole batch, up to
    # rounding. Steps, schedule, --batch-size (the whole batch) and the checkpoints mean what they mean with one GPU.
    W, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    lead, dist = rank == 0, None
    if W > 1:
        import torch.distributed as dist
        if dev != "cpu":
            dev = f"cuda:{os.environ.get('LOCAL_RANK', rank)}"
            torch.cuda.set_device(dev)
        import datetime     # (long: the helpers wait at a broadcast while the lead validates or waits for chunks)
        dist.init_process_group("gloo" if dev == "cpu" else "nccl", timeout=datetime.timedelta(days=7))
        if not lead:        # the helpers: no data, no validation, no averages, no files, no output
            sys.stdout = open(os.devnull, "w")
            a.no_tb, a.no_refs, a.avg, a.captures, a.captures_val, a.train_chunks = True, True, False, "", "", ""
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.captures and a.head != "ft":
        raise SystemExit("--captures needs --head ft")
    torch.manual_seed(a.seed)   # reproducible initialisation
    if a.freeze_trunk and (a.policy_only or not a.init_from):
        raise SystemExit("--freeze-trunk trains the value head of a net given by --init-from")
    model = CheckersTransformer(a.layers, a.dim, a.heads, value=not a.policy_only, head=a.head,
                                head_dim=a.head_dim, init=a.init, value_head=a.value_head,
                                pol_embed=a.pol_embed,
                                smolgen=(a.smolgen_channels, a.smolgen_hidden, a.smolgen_gen) if a.smolgen else None,
                                ffn=a.ffn, ff_hidden=a.ff_hidden, board_embed=a.board_embed,
                                board_embed_ff=a.board_embed_ff,
                                move_value=a.move_value_dim if a.move_value != "off" else 0,
                                attn_gate=a.attn_gate, value_bins=a.value_bins, move_graph=a.move_graph,
                                value_residual=a.value_residual, qk_norm=a.qk_norm, canon=a.canon,
                                softpick=a.softpick).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    if a.init_from:
        src = torch.load(a.init_from, map_location=dev, weights_only=False)["model"]
        own = model.state_dict()
        src = {k: v for k, v in src.items() if not (k.startswith("val.") and k in own and v.shape != own[k].shape)}
        fresh = [k for k in own if k not in src]   # only the value head may be missing (or of the other kind)
        wrong = [k for k in own if k in src and src[k].shape != own[k].shape]
        may_miss = ("val.", "mv.")                 # ... and the move-score head
        if wrong or any(not k.startswith(may_miss) for k in fresh):
            raise SystemExit(f"--init-from {a.init_from}: not the same net (layers / dim / heads / policy head); "
                             f"missing {[k for k in fresh if not k.startswith(may_miss)][:4]}, other shape {wrong[:4]}")
        model.load_state_dict({k: v for k, v in src.items() if k in own}, strict=False)
        print(f"weights from {a.init_from}; fresh: {fresh if fresh else 'nothing'}"
              + (f"; not used: {[k for k in src if k not in own]}" if any(k not in own for k in src) else ""), flush=True)
    int8_q = None
    if a.int8_qat:
        last = os.path.join(HERE, "Networks", f"{a.run}_tf_ckpt", "last.pt")
        if a.resume and os.path.exists(last):   # a resumed run keeps the numbers it started with
            int8_q = torch.load(last, map_location="cpu", weights_only=False).get("int8_q")
        if int8_q is None:
            if not a.init_from:
                raise SystemExit("--int8-qat fine-tunes a trained net: give it with --init-from")
            t_q = time.time()
            int8_q = int8_qat_fit(model, a.int8_qat, a, dev)
            print(f"int8 QAT: scales fitted to the starting net ({time.time() - t_q:.0f} s)", flush=True)
        int8_qat_apply(model, int8_q)
        print(f"int8 QAT: {len(int8_q)} products with rounded operands ({a.int8_qat})", flush=True)
    if a.fp8:
        # FP8 training (torchao, rowwise scaling) for the large products inside the blocks: attention qkv / proj
        # and the feed-forward layers; everything else stays bf16. Needs an FP8 GPU (RTX 40 / 50, compute >= 8.9).
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        n_fp8 = []

        def fp8_filter(mod, fqn):
            ok = (fqn.startswith("blocks.") and isinstance(mod, nn.Linear) and ".smol." not in fqn
                  and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 256)
            if ok:
                n_fp8.append(fqn)
            return ok
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(a.fp8),
                                   module_filter_fn=fp8_filter)
        print(f"FP8 training ({a.fp8}): {len(n_fp8)} products, e.g. {n_fp8[:3]}", flush=True)
    if a.freeze_trunk:
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("val."))
        head_p = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": [p for p in head_p if p.dim() >= 2], "weight_decay": a.weight_decay},
                                 {"params": [p for p in head_p if p.dim() < 2], "weight_decay": 0.0}],
                                lr=a.lr, betas=(0.9, 0.95), fused=dev != "cpu")
        print(f"trunk and policy head frozen: training the value head alone ({sum(p.numel() for p in head_p):,} "
              f"parameters, AdamW)", flush=True)
    elif a.optimizer in ("muon", "soap", "soap_muon"):
        # Muon for the 2-D weight matrices inside the blocks (attention qkv / proj, MLP); AdamW for the rest
        # (embeddings, square vectors, norms, biases, policy / value heads), as in Keller Jordan's recipe.
        # adjust_lr_fn "match_rms_adamw" (Moonshot): Muon's update scaled to AdamW's RMS, so the same lr / decay apply.
        muon_p = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.dim() == 2]
        muon_ids = {id(p) for p in muon_p}
        rest = [(n, p) for n, p in model.named_parameters() if id(p) not in muon_ids]
        decay = [p for n, p in rest if p.dim() >= 2 and "sq" not in n and "be_mult" not in n]
        no_decay = [p for n, p in rest if not (p.dim() >= 2 and "sq" not in n and "be_mult" not in n)]
        opt = MultiOpt([
            torch.optim.Muon(muon_p, lr=a.lr, weight_decay=a.weight_decay, momentum=0.95, nesterov=True,
                             adjust_lr_fn="match_rms_adamw") if a.optimizer == "muon" else
            SoapMuon(muon_p, mode=a.optimizer, lr=a.lr, weight_decay=a.weight_decay, freq=a.soap_freq),
            torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                              lr=a.lr, betas=(0.9, 0.95), fused=dev != "cpu")])
        print(f"optimizer: {dict(muon='Muon', soap='SOAP', soap_muon='SOAP-Muon')[a.optimizer]} for {sum(p.numel() for p in muon_p) / 1e6:.2f}M parameters in {len(muon_p)} matrices, "
              f"AdamW for {sum(p.numel() for _, p in rest) / 1e6:.2f}M", flush=True)
    else:
        decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "sq" not in n and "be_mult" not in n]
        no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "sq" not in n and "be_mult" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=a.lr, betas=(0.9, 0.95), fused=dev != "cpu")
    chunks = None
    if a.train_chunks:      # the training data as chunk files read in order (see the module text)
        chunks = E.ChunkedPolicyDataSet(a.batch_size, 5_000_000 if dev != "cpu" else 1_000_000, a.train_chunks,
                                        first=a.chunk_first, count=a.chunk_count, wait=a.chunk_wait,
                                        positions=a.positions or 0, value_clamp=a.value_clamp,
                                        movegen=a.movegen or None,
                                        scratch=a.chunk_scratch or os.path.join(a.train_chunks, ".unpacked", a.run),
                                        reshuffle=a.chunk_reshuffle)
        how = "as given" if a.positions else "counted" if chunks.exact else "estimated from the chunks present"
        a.positions = chunks.num_samples
        print(f"chunks: {chunks.count} chunks from data.c{a.chunk_first} in {a.train_chunks} "
              f"({chunks.known_at_start} present{', waiting for the rest' if a.chunk_wait else ''}); "
              f"a pass = {a.positions:,} positions ({how})", flush=True)
    elif a.positions is None:
        a.positions = 300_000_000
    if W > 1:               # the helpers take the pass length from the lead (it may come from the chunks)
        npos = torch.tensor([a.positions if lead else 0], dtype=torch.int64, device=dev)
        dist.broadcast(npos, 0)
        a.positions = int(npos[0])
    steps_per_epoch = a.positions // a.batch_size
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    stop = min(total, a.stop_after) if a.stop_after else total
    if chunks is not None:
        chunks.limit(stop)      # no chunk is unpacked past the run's last step

    if a.schedule == "wsd":
        d_start = a.decay_start if a.decay_start else int(total * (1.0 - a.decay_frac))
        d_len = max(1, a.decay_steps if a.decay_start else total - d_start)

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        if a.schedule == "wsd":
            x = min(1.0, max(0.0, (s - d_start) / d_len))
            return a.lr * (0.01 + 0.99 * (1.0 - (math.sqrt(x) if a.decay_shape == "sqrt" else x)))
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))

    ckdir = os.path.join(HERE, "Networks", f"{a.run}_tf_ckpt")
    os.makedirs(ckdir, exist_ok=True)
    step = 0
    avg_ck = None
    if a.resume and os.path.exists(os.path.join(ckdir, "last.pt")):
        ck = torch.load(os.path.join(ckdir, "last.pt"), map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)
        avg_ck = {k: ck.get(k) for k in ("ema", "swa", "swa_n")}
        if chunks and step:
            chunks.start_at(step)       # one batch per step: the chunk and the batch in it follow from the step
    print(f"run {a.run}: transformer {a.layers} x {a.dim} ({a.heads} heads, {a.head} policy head), "
          f"{nparams / 1e6:.2f}M parameters; "
          f"{a.positions:,} positions x {a.epochs} epochs = {total:,} steps of {a.batch_size}; lr {a.lr} "
          f"{'cosine' if a.schedule == 'cosine' else f'wsd (decay {a.decay_shape} from step {d_start:,}, {d_len:,} steps)'}, "
          f"{'policy only' if a.policy_only else f'{a.value_head} value head, {a.value_loss} x {a.value_weight}'}"
          f"{f', policy embedding {a.pol_embed}' if a.pol_embed else ''}"
          f"{f', smolgen {a.smolgen_channels}/{a.smolgen_hidden}/{a.smolgen_gen}' if a.smolgen else ''}"
          f"{f', feed-forward {a.ffn} (hidden {a.ff_hidden or gated_hidden(a.dim, 4)})' if a.ffn not in ('gelu', 'relu2') else ''}"
          f"{', feed-forward relu^2' if a.ffn == 'relu2' else ''}{', value residual' if a.value_residual else ''}"
          f"{', qk-norm' if a.qk_norm else ''}{f', board mixing {a.canon}' + (' (fused)' if FUSED_MIX and str(dev).startswith('cuda') else '') if a.canon else ''}{', softpick' if a.softpick else ''}"
          f"{f', label temperature {a.label_temp:g}' if a.label_temp != 20.0 else ''}"
          f"{f', policy clamp {a.policy_clamp:g}' if a.policy_clamp else ', policy clamp off'}"
          f"{f', feed-forward hidden {a.ff_hidden}' if a.ffn == 'gelu' and a.ff_hidden else ''}"
          f"{f', board embedding {a.board_embed} (ff {a.board_embed_ff or a.dim})' if a.board_embed else ''}"
          f"{f', move-score head {a.move_value} x {a.move_value_weight} (width {a.move_value_dim})' if a.move_value != 'off' else ''}"
          f"{f', policy CE x {a.policy_weight}' if a.policy_weight != 1.0 else ''}"
          f"{f', attention gate {a.attn_gate}' if a.attn_gate != 'off' else ''}"
          f"{', move-graph attention bias' if a.move_graph else ''}"
          f"{f', categorical value head {a.value_bins} buckets (HL-Gauss sigma {a.value_sigma})' if a.value_bins else ''}"
          f"; train {a.train}; val {a.val}",
          flush=True)

    a.cuda_graphs = a.cuda_graphs and dev != "cpu" and not a.no_compile
    if a.sdpa != "auto":  # set before torch.compile traces the model: the kernel is chosen at trace time
        torch.backends.cuda.enable_flash_sdp(a.sdpa == "flash")
        torch.backends.cuda.enable_mem_efficient_sdp(a.sdpa == "efficient")
        torch.backends.cuda.enable_cudnn_sdp(a.sdpa == "cudnn")
        torch.backends.cuda.enable_math_sdp(False)

    teacher = None
    if a.teacher:
        if a.head != "ft" or not a.value_bins or a.policy_only or a.freeze_trunk or a.move_value != "off":
            raise SystemExit("--teacher needs --head ft and --value-bins (no --policy-only, --freeze-trunk, --move-value)")
        sys.path.insert(0, os.path.join(HERE, "scripts"))
        from export_transformer import load_model
        teacher, t_args, t_ck = load_model(a.teacher)
        if t_args.get("head", "ft") != "ft" or t_args.get("value_bins", 0) != a.value_bins:
            raise SystemExit(f"--teacher {a.teacher}: needs a from-to policy head and {a.value_bins} value buckets")
        teacher = teacher.to(dev).requires_grad_(False)
        print(f"teacher: {a.teacher} ({t_args['layers']} x {t_args['dim']}, step {t_ck.get('step')}); share of the "
              f"policy target {a.kd_policy:g}, of the value target {a.kd_value:g}", flush=True)
        del t_ck
    teacher_p = None
    if a.teacher_policy:
        if teacher is None:
            raise SystemExit("--teacher-policy needs --teacher")
        teacher_p, t_args, t_ck = load_model(a.teacher_policy)
        if t_args.get("head", "ft") != "ft":
            raise SystemExit(f"--teacher-policy {a.teacher_policy}: needs a from-to policy head")
        teacher_p = teacher_p.to(dev).requires_grad_(False)
        print(f"teacher for the policy: {a.teacher_policy} ({t_args['layers']} x {t_args['dim']}, step {t_ck.get('step')})", flush=True)
        del t_ck

    @torch.no_grad()
    def teacher_out(tk, mm):
        """the teacher's move probabilities over the legal moves and its value distribution"""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
            tp, _tv, tz = teacher.forward_bins(tk)
            if teacher_p is not None:
                tp = teacher_p(tk)
                tp = tp[0] if isinstance(tp, tuple) else tp
        return torch.softmax(tp.float().masked_fill(~mm, E.NEG), 1), torch.softmax(tz.float(), -1)

    def micro_step(tk, qq, mm, ee, inv_n, inv_rows, t_pol=None, t_val=None):
        """one micro-batch: loss part (already divided by the batch's number of counted rows) and its CE /
        value-loss sums for logging (against the labels, also with --teacher)"""
        if a.freeze_trunk:   # no gradients below the value head; the policy CE is only logged
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
                with torch.no_grad():
                    h = model.trunk(tk)
                    ce_s = policy_ce_masked(model.policy(h), qq, mm)[0].sum() * inv_n
                vl = model.value(h)
            v_s = value_terms(vl, ee).sum() * inv_rows
            v_t = (value_ce(vl, ee, a.value_clamp) if a.value_loss == "ce" else
                   value_terms(vl, ee, a.value_clamp)).sum() * inv_rows
            return a.value_weight * v_t, ce_s, v_s.detach(), torch.zeros((), device=tk.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
            vz = None
            if model.value_bins:
                (pl_, vl, vz), mz = model.forward_bins(tk), None
            elif model.mv is None:
                (pl_, vl), mz = model(tk), None
            else:
                pl_, vl, mz = model.forward_all(tk)
        ce_r, _w = policy_ce_masked(pl_, qq, mm)
        ce_s = ce_r.sum() * inv_n
        part = ce_s if a.policy_weight == 1.0 else a.policy_weight * ce_s
        if t_pol is not None:
            kd = soft_ce_masked(pl_, t_pol, mm).sum() * inv_n
            part = a.policy_weight * ((1.0 - a.kd_policy) * ce_s + a.kd_policy * kd)
        mv_s = torch.zeros((), device=tk.device)
        if mz is not None:   # move-score head: mean over the counted rows (>= 2 moves), as the policy CE
            mv_s = move_value_loss(mz, qq, mm, a.move_value, a.value_clamp)[0].sum() * inv_n
            part = part + a.move_value_weight * mv_s
        v_s = torch.zeros((), device=tk.device)
        if vl is not None:
            v_s = value_terms(vl, ee).sum() * inv_rows
            if vz is not None:
                v_t = hl_gauss_ce(vz, ee, a.value_clamp, a.value_sigma).sum() * inv_rows
                if t_val is not None:
                    v_kd = -(t_val * F.log_softmax(vz.float(), -1)).sum() * inv_rows
                    v_t = (1.0 - a.kd_value) * v_t + a.kd_value * v_kd
            else:
                v_t = (value_ce(vl, ee, a.value_clamp) if a.value_loss == "ce" else
                       value_terms(vl, ee, a.value_clamp)).sum() * inv_rows
            part = part + a.value_weight * v_t
        return part, ce_s.detach(), v_s.detach(), mv_s.detach()

    fwd = model if (a.no_compile or dev == "cpu") else torch.compile(model)
    step_fn = micro_step if (a.no_compile or dev == "cpu") else \
        torch.compile(micro_step, mode=(("max-autotune" if a.cuda_graphs else "max-autotune-no-cudagraphs")
                                        if a.compile_mode == "max-autotune" else
                                        ("reduce-overhead" if a.cuda_graphs else "default")))
    teach = teacher_out if (teacher is None or a.no_compile or dev == "cpu") else torch.compile(teacher_out)
    refs = {} if a.no_refs else load_refs(dev, value=not a.policy_only)
    train = make_loader(a.train, a.batch_size, a.positions, True, dev, a.value_clamp, ds=chunks) if lead else None
    EB = a.eval_batch_size or a.batch_size
    a.eval_batches = a.eval_batches * a.batch_size // EB   # the same validation positions with smaller batches
    vals = [("new.val", make_loader(a.val, EB, 0, False, dev))] if lead else []
    for spec in ([] if a.policy_only or not lead else a.extra_val):
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            vals.append((name, make_loader(path, EB, 0, False, dev)))
    caps_train = CaptureBatches(a.captures, a.batch_size, True, dev) if a.captures else None
    caps_val = CaptureBatches(a.captures_val, EB, False, dev) if a.captures_val else None
    n_cap = round(a.capture_frac * a.batch_size) if caps_train else 0
    n_mix = max(1, round(a.mix_frac * a.batch_size)) if a.mix and lead else 0
    mix_train = make_loader(a.mix, n_mix, 0, True, dev, a.value_clamp) if n_mix else None
    mix_iter = iter(mix_train) if n_mix else None
    if n_mix:
        print(f"mixed in: {a.mix}, {n_mix} rows per batch of {a.batch_size} quiet positions", flush=True)
    if caps_train and not a.no_prefetch:
        caps_train.start_prefetch(n_cap)
    if caps_train:
        print(f"captures: {caps_train.n_pos:,} training positions ({a.captures}), {n_cap} per batch of "
              f"{a.batch_size} quiet positions" + (f"; validation {caps_val.n_pos:,}" if caps_val else ""), flush=True)
    ref_done = set()
    ref_cache = {}          # set -> {reference name: metrics}: drawn again at every validation (a flat line)
    t0, seen, run_pol, run_val, run_mv = time.time(), 0, 0.0, 0.0, 0.0
    tb = None
    if not a.no_tb:
        from torch.utils.tensorboard import SummaryWriter
        root = os.path.join(HERE, "lightning_logs", f"{a.run}_tf")
        os.makedirs(root, exist_ok=True)
        ver = 0
        while os.path.exists(os.path.join(root, f"version_{ver}")):
            ver += 1
        tb = SummaryWriter(os.path.join(root, f"version_{ver}"))
        print(f"TensorBoard: {os.path.join(root, f'version_{ver}')}", flush=True)

    tb_layout = {}          # custom-scalars layout: one chart per set and metric with the net and its reference

    def tb_val(setname, res):
        """one run (this version_N): tags "<set>/<metric>/<model>"; the Custom Scalars tab shows the net and
        its reference (embedded NNUE / most material) in one chart per metric"""
        if not tb:
            return
        res = {**ref_cache.setdefault(setname, {}), **res}
        for model_name, metrics in res.items():
            if model_name != "transformer":
                ref_cache[setname][model_name] = metrics
        new_chart = False
        for model_name, metrics in res.items():
            for metric, v in metrics.items():
                tag = f"{setname}/{metric}/{model_name}"
                tb.add_scalar(tag, v, step)
                charts = tb_layout.setdefault(setname, {})
                if tag not in charts.setdefault(metric, []):
                    charts[metric].append(tag)
                    new_chart = True
        if new_chart:
            tb.add_custom_scalars({sn: {m: ["Multiline", tags] for m, tags in ch.items()}
                                   for sn, ch in tb_layout.items()})
        tb.flush()

    # --avg: averaged copies of the trained parameters (the net has no batch norm: nothing to recompute)
    avg_p = [prm for prm in model.parameters() if prm.requires_grad] if a.avg else []
    avg_names = [n for n, prm in model.named_parameters() if prm.requires_grad] if a.avg else []
    ema = swa = None
    swa_n, swa_from = 0, int(a.swa_start * total)
    ema_keep = 0.5 ** (1.0 / max(1, a.ema_half))
    if a.avg:
        old = avg_ck or {}
        ema = [t.to(dev) for t in old["ema"]] if old.get("ema") else [prm.detach().clone() for prm in avg_p]
        if old.get("swa"):
            swa, swa_n = [t.to(dev) for t in old["swa"]], int(old["swa_n"])
        print(f"weight averaging: EMA half-life {a.ema_half:,} steps, SWA from step {swa_from:,}"
              + (f" (resumed: SWA over {swa_n:,} steps so far)" if swa_n else ""), flush=True)

    @torch.no_grad()
    def avg_update():
        nonlocal swa, swa_n
        torch._foreach_lerp_(ema, [prm.detach() for prm in avg_p], 1.0 - ema_keep)
        if step > swa_from:
            if swa is None:
                swa, swa_n = [prm.detach().clone() for prm in avg_p], 1
            else:
                swa_n += 1
                torch._foreach_lerp_(swa, [prm.detach() for prm in avg_p], 1.0 / swa_n)

    @torch.no_grad()
    def avg_swap(other):
        """exchanges the model's parameters with a list of tensors (and back with a second call)"""
        for prm, t in zip(avg_p, other):
            tmp = prm.detach().clone()
            prm.copy_(t)
            t.copy_(tmp)

    def save():
        if not lead:
            return
        if W > 1:           # the processes take the same steps: check that they still hold the same weights
            command(cmd=2)
            d = sync_weights()
            if d:
                print(f"weights of the {W} processes differed by up to {d:.2e} (now the lead's)", flush=True)
        ck_out = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}
        if int8_q is not None:
            ck_out["int8_q"] = int8_q
        if a.avg:
            ck_out["ema"], ck_out["swa"], ck_out["swa_n"] = ema, swa, swa_n
            for tag, w in (("ema", ema), ("swa", swa)):     # as checkpoints of their own, for the exports
                if w is None:
                    continue
                sd = {k: v.clone() for k, v in model.state_dict().items()}
                for n, t in zip(avg_names, w):
                    sd[n] = t.clone()
                one = {"model": sd, "step": step, "args": vars(a), "averaged": tag}
                if int8_q is not None:
                    one["int8_q"] = int8_q
                torch.save(one, os.path.join(ckdir, f"{tag}.pt.tmp"))
                os.replace(os.path.join(ckdir, f"{tag}.pt.tmp"), os.path.join(ckdir, f"{tag}.pt"))
        torch.save(ck_out, os.path.join(ckdir, "last.pt.tmp"))
        os.replace(os.path.join(ckdir, "last.pt.tmp"), os.path.join(ckdir, "last.pt"))

    def validate():
        # the references are evaluated once per set (their numbers do not change)
        for name, loader in vals:
            res = evaluate(model, loader, dev, refs if name not in ref_done else {}, a.eval_batches)
            ref_done.add(name)
            print(f"validation on {name} after step {step}:\n{fmt(res)}", flush=True)
            tb_val(f"val {name}", res)
        if caps_val:
            res = evaluate_captures(model, caps_val, dev)
            print(f"validation on the capture positions after step {step}:\n{fmt(res)}", flush=True)
            tb_val("val captures", res)
        for tag, w in (("ema", ema), ("swa", swa)):     # --avg: the same sets with the averaged weights
            if w is None:
                continue
            avg_swap(w)
            try:
                for name, loader in vals:
                    res = {f"transformer-{tag}": evaluate(model, loader, dev, {}, a.eval_batches)["transformer"]}
                    print(f"validation on {name} after step {step} ({tag.upper()} weights):\n{fmt(res)}", flush=True)
                    tb_val(f"val {name}", res)
                if caps_val:
                    res = {f"transformer-{tag}": evaluate_captures(model, caps_val, dev)["transformer"]}
                    print(f"validation on the capture positions after step {step} ({tag.upper()} weights):\n{fmt(res)}",
                          flush=True)
                    tb_val("val captures", res)
            finally:
                avg_swap(w)

    import signal
    term = []
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))   # (the checkpoint is written at a step boundary)
    last_save = time.time()
    model.train()
    gparams = [prm for prm in model.parameters() if prm.requires_grad]
    ended = []

    def lead_batches():
        for ev, bk, x, q, m in train:
            tok, evs = tokens_from_inputs(x), ev.view(-1)
            if a.head == "ft":
                q, m = enc_to_ft(q, 0.0), enc_to_ft(m, False)
            if n_mix:   # rows of the --mix file appended to the batch (the loader repeats the file)
                mev, _mbk, mx, mq, mm_ = next(mix_iter)
                tok, evs = torch.cat([tok, tokens_from_inputs(mx)]), torch.cat([evs, mev.view(-1)])
                if a.head == "ft":
                    mq, mm_ = enc_to_ft(mq, 0.0), enc_to_ft(mm_, False)
                q, m = torch.cat([q, mq]), torch.cat([m, mm_])
            if n_cap:   # capture rows appended to the batch (one forward pass)
                croot, ctok, cq, cm, _ = caps_train.sample(n_cap)
                tok, evs = torch.cat([tok, ctok]), torch.cat([evs, croot])
                q, m = torch.cat([q, cq]), torch.cat([m, cm])
            yield tok, evs, q, m

    def command(rows=0, cols=0, cmd=0, tcols=0):
        """lead: tells the helpers what comes next (0 a batch, 1 the end, 2 the lead's weights)"""
        dist.broadcast(torch.tensor([rows, cols, cmd, tcols], dtype=torch.int64, device=dev), 0)

    @torch.no_grad()
    def sync_weights():
        """every process takes the lead's weights; returns the largest difference a helper had (the processes
        compute the same update, so this is rounding at most)"""
        flat = torch.cat([prm.detach().reshape(-1).float() for prm in model.parameters()])
        mine = flat.clone()
        dist.broadcast(flat, 0)
        diff = (flat - mine).abs().max().reshape(1)
        o = 0
        for prm in model.parameters():
            prm.copy_(flat[o:o + prm.numel()].view_as(prm))
            o += prm.numel()
        dist.all_reduce(diff, dist.ReduceOp.MAX)
        return float(diff)

    def helper_batches():
        while True:
            head = torch.zeros(4, dtype=torch.int64, device=dev)
            dist.broadcast(head, 0)
            rows, cols, cmd, tcols = (int(v) for v in head)
            if cmd == 1:
                ended.append(1)
                return
            if cmd == 2:
                sync_weights()
                continue
            tok = torch.zeros(rows, tcols, dtype=torch.int64, device=dev)
            evs = torch.zeros(rows, dtype=torch.float32, device=dev)
            q = torch.zeros(rows, cols, dtype=torch.float32, device=dev)
            m = torch.zeros(rows, cols, dtype=torch.uint8, device=dev)
            for t in (tok, evs, q, m):
                dist.broadcast(t, 0)
            yield tok, evs, q, m.bool()

    if W > 1 and lead:
        command(cmd=2)
        sync_weights()      # one starting point for all (the initialisation is seeded, this makes it certain)
        print(f"{W} processes, one per GPU: each computes every {W}th row of the batch of {a.batch_size}", flush=True)
    while step < stop and not term and not ended:
        for tok, evs, q, m in (lead_batches() if lead else helper_batches()):
            if lead and (step >= stop or term):
                break
            if W > 1 and lead:   # the lead computes with exactly what it sends
                command(tok.shape[0], q.shape[1], 0, tok.shape[1])
                tok, evs, q, m = (tok.long().contiguous(), evs.float().contiguous(), q.float().contiguous(),
                                  m.to(torch.uint8).contiguous())
                for t in (tok, evs, q, m):
                    dist.broadcast(t, 0)
                m = m.bool()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            # --accum K: the batch in K micro-batches, gradients summed; each part's CE is divided by the number
            # of counted rows (>= 2 moves) of the WHOLE batch, i.e. the same update as one pass over the batch
            # (loss = mean CE over the counted rows), with less GPU memory
            opt.zero_grad(set_to_none=True)
            inv_n = 1.0 / (m.sum(1) >= 2).sum().clamp(min=1).float()
            inv_rows = torch.tensor(1.0 / tok.shape[0], device=tok.device)
            if W > 1:       # this process's rows; the scales above stay those of the whole batch
                whole = (tok, evs, q, m)
                tok, evs, q, m = tok[rank::W], evs[rank::W], q[rank::W], m[rank::W]
            if a.cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            ce_t, vloss, mvloss = 0.0, 0.0, 0.0
            for tk, qq, mm, ee in zip(tok.chunk(a.accum), q.chunk(a.accum), m.chunk(a.accum), evs.chunk(a.accum)):
                if teacher is None:
                    part, ce_s, v_s, mv_s = step_fn(tk, qq, mm, ee, inv_n, inv_rows)
                else:
                    # (the teacher in two halves: less memory at a time, same numbers)
                    t_parts = [teach(t2, m2) for t2, m2 in zip(tk.chunk(2), mm.chunk(2))]
                    part, ce_s, v_s, mv_s = step_fn(tk, qq, mm, ee, inv_n, inv_rows,
                                                    *(torch.cat(t) for t in zip(*t_parts)))
                part.backward()
                ce_t, vloss, mvloss = ce_t + ce_s.clone(), vloss + v_s.clone(), mvloss + mv_s.clone()
            ce = ce_t.reshape(1)
            vl = None if a.policy_only else True
            if W > 1:       # the gradients of all processes summed = the whole batch's gradient
                flat = torch.cat([(prm.grad if prm.grad is not None else torch.zeros_like(prm)).reshape(-1).float()
                                  for prm in gparams])
                dist.all_reduce(flat)
                o = 0
                for prm in gparams:     # (a gradient that is None is None in every process: same net, same rows)
                    if prm.grad is not None:
                        prm.grad.copy_(flat[o:o + prm.numel()].view_as(prm))
                    o += prm.numel()
                ce_t, vloss, mvloss = ce_t * W, vloss * W, mvloss * W   # (the log: this process's share x N)
                ce = ce_t.reshape(1)
                if lead and step == 0 and os.environ.get("DH_TF_DIST_CHECK"):   # test: the whole batch here alone
                    summed = [None if prm.grad is None else prm.grad.clone() for prm in gparams]
                    opt.zero_grad(set_to_none=True)
                    wt, we, wq, wm = whole
                    for tk, qq, mm, ee in zip(wt.chunk(a.accum), wq.chunk(a.accum), wm.chunk(a.accum),
                                              we.chunk(a.accum)):
                        step_fn(tk, qq, mm, ee, inv_n, inv_rows)[0].backward()
                    worst = max(float((prm.grad - g).abs().max() / g.abs().max().clamp(min=1e-12))
                                for prm, g in zip(gparams, summed) if g is not None)
                    print(f"DH_TF_DIST_CHECK: summed gradients of {W} processes against the whole batch in one: "
                          f"largest difference {worst:.2e} of the tensor's largest entry", flush=True)
                    for prm, g in zip(gparams, summed):
                        prm.grad = g
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if not lead:
                continue
            if a.avg:
                avg_update()
            seen += a.batch_size
            run_pol += float(ce.mean().detach()) if step % 100 == 0 else 0.0
            run_val += float(vloss.detach()) if step % 100 == 0 else 0.0
            if a.move_value != "off" and step % 100 == 0:
                run_mv += float(mvloss.detach())
                if tb:
                    tb.add_scalar("train/move-score loss (batch)", float(mvloss.detach()), step)
            if tb and step % 100 == 0:
                tb.add_scalar("train/policy CE (batch)", float(ce.mean().detach()), step)
                if vl is not None:
                    tb.add_scalar("train/value loss (batch)", float(vloss.detach()), step)
                tb.add_scalar("train/lr", lr_at(step), step)
                tb.add_scalar("train/positions per s", seen / (time.time() - t0), step)
            if step % 2000 == 0:
                dt = time.time() - t0
                mem = (f"  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB;" if dev != "cpu" else "")
                print(f"step {step}/{total}  {seen / dt:,.0f} pos/s{mem}  lr {lr_at(step):.2e}  policy CE {run_pol / 20:.4f}  "
                      f"value loss {run_val / 20:.6f}  "
                      + (f"move-score loss {run_mv / 20:.4f}  " if a.move_value != "off" else "")
                      + f"(eta {(total - step) * a.batch_size / max(seen / dt, 1) / 3600:.1f} h)", flush=True)
                run_pol = run_val = run_mv = 0.0
            if step % a.eval_every == 0 or step == stop:
                save()
                validate()
                if teacher is not None:     # the validation's cached blocks back to the card before the next step
                    import gc
                    used = torch.cuda.memory_allocated() / 2**30
                    gc.collect()
                    torch.cuda.empty_cache()
                    left = torch.cuda.memory_allocated() / 2**30
                    print(f"GPU memory after the validation: {used:.2f} GB used, {left:.2f} GB after the clean-up, "
                          f"{torch.cuda.memory_reserved() / 2**30:.2f} GB reserved", flush=True)
                    lim = float(os.environ.get("DH_TF_MEM_RESTART_GB", "0"))
                    if lim and left > lim and step < stop:  # (memory in use grows slowly over the validations)
                        print(f"GPU memory in use above {lim:g} GB: ending at step {step}, spot_train.sh starts the "
                              f"run again from the checkpoint just written", flush=True)
                        if tb:
                            tb.close()
                        os._exit(75)
                last_save = time.time()
            elif a.ckpt_minutes and time.time() - last_save >= a.ckpt_minutes * 60:
                save()
                last_save = time.time()
    save()                  # (with several processes: also the last weight check, the helpers still listen)
    if W > 1 and lead:
        command(cmd=1)      # the helpers end
    if term:
        print(f"SIGTERM: checkpoint written at step {step}, ending (continue with --resume)", flush=True)
    if tb:
        tb.close()
    if caps_train:
        caps_train.close()
    if not term:
        print("done", flush=True)       # (the last line of a finished run: spot_train.sh looks for it)
    if chunks:
        chunks.stop_waiting()           # a loader thread waiting for a chunk can end
    if hasattr(train, "close"):
        train.close()
    if chunks:
        chunks.close()                  # deletes the unpacked copies
    if term:
        sys.exit(143)


if __name__ == "__main__":
    main()
