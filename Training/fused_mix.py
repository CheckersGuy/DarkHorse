"""Fused LayerNorm + board mixing (train_transformer.py --canon, 2026-12-19): y = BoardMix(LayerNorm(h)) in one
Triton kernel forward and one backward, so the normalised tensor never goes through memory on its own (PyTorch's
compiler writes it out in full before the mixing can read the neighbours: ~9 % of a step at 8 x 512).

    n = (h - mean) * rstd * gamma + beta                              (LayerNorm over the channels, eps as nn.LayerNorm)
    y_t = n_t * (1 + w0) + sum_d w_d * n_{nb(t, d)}                   (missing neighbours count as 0)

h [B, 32, D] (any float type, computed in fp32), y in `out_dtype` (bf16 under autocast: what the following linear
layer reads anyway). Backward: dn_u = dy_u (1 + w0) + sum_d w_d dy_{inv(u, d)} (inv(u, d) = the square whose
d-neighbour is u; each square is the d-neighbour of at most one), the LayerNorm backward on dn, and the weight
gradients summed over positions in groups of G (partial sums, then one sum over the groups). Registered as a
torch.library custom op with its autograd formula, so torch.compile keeps it inside the compiled step.
Checked against the PyTorch formulation (check() below)."""
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

CB = 64          # channels per block
G = 4            # positions per program in the backward kernel (partial weight gradients per program)


@triton.jit
def _stats(h_ptr, base, t, D, CBk: tl.constexpr):
    s = tl.zeros([32], tl.float32)
    for c0 in range(0, D, CBk):
        c = c0 + tl.arange(0, CBk)
        s += tl.sum(tl.load(h_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32), 1)
    mean = s / D
    v = tl.zeros([32], tl.float32)
    for c0 in range(0, D, CBk):
        c = c0 + tl.arange(0, CBk)
        x = tl.load(h_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32) - mean[:, None]
        v += tl.sum(x * x, 1)
    return mean, v / D


@triton.jit
def _fwd_kernel(h_ptr, g_ptr, b_ptr, w_ptr, nb_ptr, y_ptr, mean_ptr, rstd_ptr, D, eps, CBk: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, 32)
    base = pid * 32 * D
    mean, var = _stats(h_ptr, base, t, D, CBk)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + pid * 32 + t, mean)
    tl.store(rstd_ptr + pid * 32 + t, rstd)
    tl.debug_barrier()
    n0 = tl.load(nb_ptr + t * 4 + 0); v0 = n0 < 32; n0 = tl.where(v0, n0, 0)
    n1 = tl.load(nb_ptr + t * 4 + 1); v1 = n1 < 32; n1 = tl.where(v1, n1, 0)
    n2 = tl.load(nb_ptr + t * 4 + 2); v2 = n2 < 32; n2 = tl.where(v2, n2, 0)
    n3 = tl.load(nb_ptr + t * 4 + 3); v3 = n3 < 32; n3 = tl.where(v3, n3, 0)
    m0 = tl.load(mean_ptr + pid * 32 + n0); r0 = tl.load(rstd_ptr + pid * 32 + n0)
    m1 = tl.load(mean_ptr + pid * 32 + n1); r1 = tl.load(rstd_ptr + pid * 32 + n1)
    m2 = tl.load(mean_ptr + pid * 32 + n2); r2 = tl.load(rstd_ptr + pid * 32 + n2)
    m3 = tl.load(mean_ptr + pid * 32 + n3); r3 = tl.load(rstd_ptr + pid * 32 + n3)
    for c0 in range(0, D, CBk):
        c = c0 + tl.arange(0, CBk)
        gam = tl.load(g_ptr + c)[None, :]
        bet = tl.load(b_ptr + c)[None, :]
        x = tl.load(h_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32)
        acc = ((x - mean[:, None]) * rstd[:, None] * gam + bet) * (1.0 + tl.load(w_ptr + c)[None, :])
        x = tl.load(h_ptr + base + n0[:, None] * D + c[None, :]).to(tl.float32)
        acc += tl.where(v0[:, None], (x - m0[:, None]) * r0[:, None] * gam + bet, 0.0) * tl.load(w_ptr + D + c)[None, :]
        x = tl.load(h_ptr + base + n1[:, None] * D + c[None, :]).to(tl.float32)
        acc += tl.where(v1[:, None], (x - m1[:, None]) * r1[:, None] * gam + bet, 0.0) * tl.load(w_ptr + 2 * D + c)[None, :]
        x = tl.load(h_ptr + base + n2[:, None] * D + c[None, :]).to(tl.float32)
        acc += tl.where(v2[:, None], (x - m2[:, None]) * r2[:, None] * gam + bet, 0.0) * tl.load(w_ptr + 3 * D + c)[None, :]
        x = tl.load(h_ptr + base + n3[:, None] * D + c[None, :]).to(tl.float32)
        acc += tl.where(v3[:, None], (x - m3[:, None]) * r3[:, None] * gam + bet, 0.0) * tl.load(w_ptr + 4 * D + c)[None, :]
        tl.store(y_ptr + base + t[:, None] * D + c[None, :], acc.to(y_ptr.dtype.element_ty))


@triton.jit
def _dn(dy_ptr, base, t, c, D, i0, u0, i1, u1, i2, u2, i3, u3, w0, w1, w2, w3, w4):
    """dn for the tokens t at channels c, and the four looked-up dy rows"""
    dy = tl.load(dy_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32)
    d0 = tl.where(u0[:, None], tl.load(dy_ptr + base + i0[:, None] * D + c[None, :]).to(tl.float32), 0.0)
    d1 = tl.where(u1[:, None], tl.load(dy_ptr + base + i1[:, None] * D + c[None, :]).to(tl.float32), 0.0)
    d2 = tl.where(u2[:, None], tl.load(dy_ptr + base + i2[:, None] * D + c[None, :]).to(tl.float32), 0.0)
    d3 = tl.where(u3[:, None], tl.load(dy_ptr + base + i3[:, None] * D + c[None, :]).to(tl.float32), 0.0)
    dn = dy * (1.0 + w0) + d0 * w1 + d1 * w2 + d2 * w3 + d3 * w4
    return dn, dy, d0, d1, d2, d3


@triton.jit
def _bwd_kernel(h_ptr, dy_ptr, g_ptr, b_ptr, w_ptr, inv_ptr, mean_ptr, rstd_ptr, part_ptr, dh_ptr, B, D,
                CBk: tl.constexpr, Gk: tl.constexpr):
    """Gk positions per program, each in two passes over the channels: 1. the row sums of the LayerNorm backward
    (sum dxhat, sum dxhat xhat; dxhat = dn gamma), 2. dh = rstd (dxhat - (sum dxhat + xhat sum dxhat xhat) / D) and
    the weight-gradient partial sums of this program (its own rows of part: read-add-write, no atomics)"""
    pid = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, 32)
    i0 = tl.load(inv_ptr + t * 4 + 0); u0 = i0 < 32; i0 = tl.where(u0, i0, 0)
    i1 = tl.load(inv_ptr + t * 4 + 1); u1 = i1 < 32; i1 = tl.where(u1, i1, 0)
    i2 = tl.load(inv_ptr + t * 4 + 2); u2 = i2 < 32; i2 = tl.where(u2, i2, 0)
    i3 = tl.load(inv_ptr + t * 4 + 3); u3 = i3 < 32; i3 = tl.where(u3, i3, 0)
    pp = part_ptr + pid * 7 * D
    for p in range(Gk):
        pos = pid * Gk + p
        if pos < B:
            base = pos * 32 * D
            mean = tl.load(mean_ptr + pos * 32 + t)
            rstd = tl.load(rstd_ptr + pos * 32 + t)
            s1 = tl.zeros([32], tl.float32)
            s2 = tl.zeros([32], tl.float32)
            for c0 in range(0, D, CBk):
                c = c0 + tl.arange(0, CBk)
                gam = tl.load(g_ptr + c)[None, :]
                w0 = tl.load(w_ptr + c)[None, :]
                w1 = tl.load(w_ptr + D + c)[None, :]
                w2 = tl.load(w_ptr + 2 * D + c)[None, :]
                w3 = tl.load(w_ptr + 3 * D + c)[None, :]
                w4 = tl.load(w_ptr + 4 * D + c)[None, :]
                xhat = (tl.load(h_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32) - mean[:, None]) * rstd[:, None]
                dn, dy, d0, d1, d2, d3 = _dn(dy_ptr, base, t, c, D, i0, u0, i1, u1, i2, u2, i3, u3, w0, w1, w2, w3, w4)
                dxh = dn * gam
                s1 += tl.sum(dxh, 1)
                s2 += tl.sum(dxh * xhat, 1)
            s1 = s1 / D
            s2 = s2 / D
            for c0 in range(0, D, CBk):
                c = c0 + tl.arange(0, CBk)
                gam = tl.load(g_ptr + c)[None, :]
                bet = tl.load(b_ptr + c)[None, :]
                w0 = tl.load(w_ptr + c)[None, :]
                w1 = tl.load(w_ptr + D + c)[None, :]
                w2 = tl.load(w_ptr + 2 * D + c)[None, :]
                w3 = tl.load(w_ptr + 3 * D + c)[None, :]
                w4 = tl.load(w_ptr + 4 * D + c)[None, :]
                xhat = (tl.load(h_ptr + base + t[:, None] * D + c[None, :]).to(tl.float32) - mean[:, None]) * rstd[:, None]
                dn, dy, d0, d1, d2, d3 = _dn(dy_ptr, base, t, c, D, i0, u0, i1, u1, i2, u2, i3, u3, w0, w1, w2, w3, w4)
                dh = rstd[:, None] * (dn * gam - s1[:, None] - xhat * s2[:, None])
                tl.store(dh_ptr + base + t[:, None] * D + c[None, :], dh.to(dh_ptr.dtype.element_ty))
                n = xhat * gam + bet
                q = pp + c
                if p == 0:
                    tl.store(q, tl.sum(n * dy, 0)); tl.store(q + D, tl.sum(n * d0, 0))
                    tl.store(q + 2 * D, tl.sum(n * d1, 0)); tl.store(q + 3 * D, tl.sum(n * d2, 0))
                    tl.store(q + 4 * D, tl.sum(n * d3, 0)); tl.store(q + 5 * D, tl.sum(dn * xhat, 0))
                    tl.store(q + 6 * D, tl.sum(dn, 0))
                else:
                    tl.store(q, tl.load(q) + tl.sum(n * dy, 0)); tl.store(q + D, tl.load(q + D) + tl.sum(n * d0, 0))
                    tl.store(q + 2 * D, tl.load(q + 2 * D) + tl.sum(n * d1, 0))
                    tl.store(q + 3 * D, tl.load(q + 3 * D) + tl.sum(n * d2, 0))
                    tl.store(q + 4 * D, tl.load(q + 4 * D) + tl.sum(n * d3, 0))
                    tl.store(q + 5 * D, tl.load(q + 5 * D) + tl.sum(dn * xhat, 0))
                    tl.store(q + 6 * D, tl.load(q + 6 * D) + tl.sum(dn, 0))
            tl.debug_barrier()      # the next position reads these partial sums back (other threads may hold them)


@triton_op("dh::lnmix_fwd", mutates_args={})
def lnmix_fwd(h: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w: torch.Tensor, nb: torch.Tensor,
              inv: torch.Tensor, eps: float, out_bf16: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = h.shape
    y = torch.empty((B, T, D), dtype=torch.bfloat16 if out_bf16 else h.dtype, device=h.device)
    mean = torch.empty((B, T), dtype=torch.float32, device=h.device)
    rstd = torch.empty((B, T), dtype=torch.float32, device=h.device)
    wrap_triton(_fwd_kernel)[(B,)](h, gamma, beta, w, nb, y, mean, rstd, D, eps, CBk=CB, num_warps=4)
    return y, mean, rstd


@triton_op("dh::lnmix_bwd", mutates_args={})
def lnmix_bwd(dy: torch.Tensor, h: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, w: torch.Tensor,
              inv: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = h.shape
    ngroups = (B + G - 1) // G
    part = torch.zeros((ngroups, 7, D), dtype=torch.float32, device=h.device)
    dh = torch.empty_like(h)
    wrap_triton(_bwd_kernel)[(ngroups,)](h, dy, gamma, beta, w, inv, mean, rstd, part, dh, B, D, CBk=CB, Gk=G,
                                         num_warps=4)
    tot = part.sum(0)                                 # [7, D]
    return dh, tot[5].clone(), tot[6].clone(), tot[:5].reshape(-1).clone()   # (outputs may not share memory)


def _setup(ctx, inputs, output):
    h, gamma, beta, w, nb, inv, eps, out_bf16 = inputs
    _, mean, rstd = output
    ctx.save_for_backward(h, gamma, beta, w, inv, mean, rstd)


def _backward(ctx, dy, _dmean, _drstd):
    h, gamma, beta, w, inv, mean, rstd = ctx.saved_tensors
    dh, dg, db, dw = lnmix_bwd(dy.contiguous(), h, gamma, beta, w, inv, mean, rstd)
    return dh, dg.to(gamma.dtype), db.to(beta.dtype), dw.to(w.dtype), None, None, None, None


lnmix_fwd.register_autograd(_backward, setup_context=_setup)


def ln_mix(h, ln, mix):
    """mix(ln(h)) with nn.LayerNorm ln and train_transformer.BoardMix mix (its weights w [5 * D] and int32 tables
    nb32 / inv32: [32, 4] neighbour per direction, 32 = none, and the inverse); y in bf16 under CUDA autocast"""
    out_bf16 = torch.is_autocast_enabled("cuda")
    y, _, _ = lnmix_fwd(h.contiguous(), ln.weight, ln.bias, mix.w, mix.nb32, mix.inv32, ln.eps, out_bf16)
    return y


def check(B=37, D=128, dev="cuda"):
    """the fused op against nn.LayerNorm + BoardMix in fp32: outputs and all gradients"""
    import train_transformer as T
    torch.manual_seed(0)
    ln, bm = torch.nn.LayerNorm(D).to(dev), T.BoardMix(D).to(dev)
    with torch.no_grad():
        bm.w.copy_(torch.randn(5 * D) * 0.5); ln.weight.copy_(1 + torch.randn(D) * 0.3); ln.bias.copy_(torch.randn(D) * 0.3)
    h = (torch.randn(B, 32, D, device=dev) * 2 + 0.5).requires_grad_()
    gy = torch.randn(B, 32, D, device=dev)
    ref = bm(ln(h))
    gr = torch.autograd.grad((ref * gy).sum(), [h, ln.weight, ln.bias, bm.w])
    y = ln_mix(h, ln, bm)
    gf = torch.autograd.grad((y * gy).sum(), [h, ln.weight, ln.bias, bm.w])
    rel = lambda a, b: ((a - b).abs().max() / b.abs().max()).item()   # noqa: E731
    return {"y": rel(y, ref), "dh": rel(gf[0], gr[0]), "dgamma": rel(gf[1], gr[1]), "dbeta": rel(gf[2], gr[2]),
            "dw": rel(gf[3], gr[3])}
