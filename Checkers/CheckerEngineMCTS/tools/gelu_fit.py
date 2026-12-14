"""The polynomial of the kernels' GELU (tf_kernels.cu, gelu): branch-free, without exp or division.
Phi(y) = 0.5 + y P(u), y = x clamped to +-L, u = y^2 scaled to [-1, 1]; gelu(x) = x Phi(y). P by Chebyshev
interpolation, converted to monomials in u, checked in fp32 Horner form against x Phi(x) on [-12, 12].
  python gelu_fit.py            the error table for L = 4 / 4.5 / 5 and degrees 6-11
  python gelu_fit.py 4.5 9      also prints the coefficients (lowest first) used in the kernel
Needs numpy (the training venv)."""
import numpy as np
from math import erf, sqrt
import sys
def phi(y): return 0.5 * (1.0 + np.vectorize(erf)(y / sqrt(2.0)))
def fit(L, deg):
    # nodes in u in [-1, 1], t = (u + 1) / 2 * L^2
    k = np.arange(4 * deg + 8)
    u = np.cos(np.pi * (k + 0.5) / len(k))
    t = (u + 1) / 2 * L * L
    y = np.sqrt(t)
    g = np.where(y > 1e-9, (phi(y) - 0.5) / np.maximum(y, 1e-30), 1 / sqrt(2 * np.pi))
    c = np.polynomial.chebyshev.chebfit(u, g, deg)
    return np.polynomial.chebyshev.cheb2poly(c)  # monomial coefficients in u, lowest first
def check(L, coef):
    x = np.linspace(-12, 12, 2_400_001).astype(np.float32)
    y = np.clip(x, np.float32(-L), np.float32(L))
    u = (y * y * np.float32(2.0 / (L * L)) - np.float32(1.0)).astype(np.float32)
    p = np.full_like(u, np.float32(coef[-1]))
    for c in coef[-2::-1]:
        p = (p * u + np.float32(c)).astype(np.float32)   # (no fma in numpy: slightly worse than the GPU)
    ph = (np.float32(0.5) + y * p).astype(np.float32)
    g = (x * ph).astype(np.float32)
    xd = x.astype(np.float64)
    true = xd * phi(xd)
    err = np.abs(g - true)
    rel = err / np.maximum(np.abs(true), 1e-3)
    return err.max(), rel.max(), ph.min(), ph.max(), float(x[err.argmax()])
for L in (4.0, 4.5, 5.0):
    for deg in (6, 7, 8, 9, 10, 11):
        coef = fit(L, deg)
        e, r, lo, hi, at = check(L, coef)
        print(f"L {L} degree {deg:2d}: max |gelu error| {e:.2e} (at x = {at:+.2f}), max relative (floor 1e-3) {r:.2e}, Phi range [{lo:.2e}, {hi:.8f}]")
if len(sys.argv) > 2:
    L, deg = float(sys.argv[1]), int(sys.argv[2])
    coef = fit(L, deg)
    print("L", L, "scale", repr(2.0 / (L * L)))
    print(", ".join(f"{c:.9e}f" for c in coef))
