"""Unit changes of tunable search parameters, for SPSA state files written with an older engine.

2026-12-07: LMP_TAIL_1..6 in units of 1e-5 instead of 1e-4 (x10; old range 1..300, new 0..3000);
FH_BLEND_K (1..8) became FH_BLEND_K_X4 (x4, 0 = off); later the same day one tail per depth: LMP_TAIL_6 covered
depths 6-8 before, a state without LMP_TAIL_7 gets LMP_TAIL_7 = LMP_TAIL_8 = its LMP_TAIL_6. A state's own parameter list shows which
units it was written in (old tail range max 300, the old name FH_BLEND_K)."""


def convert(params, theta):
    """(name, value) pairs of a state in the CURRENT units; params/theta as stored in the state"""
    out = []
    for p, t in zip(params, theta):
        n = p["name"]
        if n.startswith("LMP_TAIL_") and p.get("max") == 300:
            out.append((n, t * 10))
        elif n == "FH_BLEND_K":
            out.append(("FH_BLEND_K_X4", t * 4))
        else:
            out.append((n, t))
    names = {n for n, _ in out}
    if "LMP_TAIL_6" in names and "LMP_TAIL_7" not in names:
        t6 = dict(out)["LMP_TAIL_6"]
        out += [("LMP_TAIL_7", t6), ("LMP_TAIL_8", t6)]
    return out


def tuned_flags(params):
    """name (current units) -> tuned in that run"""
    f = {("FH_BLEND_K_X4" if p["name"] == "FH_BLEND_K" else p["name"]):
         bool(p.get("tune")) and p.get("c_end", 0) > 0 for p in params}
    if "LMP_TAIL_6" in f and "LMP_TAIL_7" not in f:
        f["LMP_TAIL_7"] = f["LMP_TAIL_8"] = f["LMP_TAIL_6"]
    return f
