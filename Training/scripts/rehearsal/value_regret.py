#!/usr/bin/env python3
"""value_regret.py NET [NET...] -- SET.pol1: what a value-only player picks, scored against the set's labels.

For every quiet position of the set and every legal move (all simple moves, the positions have no capture), the
position after the move is evaluated by the net's value head (from the opponent's view); the move whose result the
opponent rates worst is the value-only choice. Its regret = best label score - label score of that move (scores
clamped to +-500, as the policy regret). Also the policy head's choice for comparison. Unlike the engine's
--value_greedy, a position after the move in which the opponent must capture is evaluated directly (no capture
resolution). Run through gpu_cap.py."""
import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TR); sys.path.insert(0, os.path.join(TR, "scripts"))
import train_transformer as T                     # noqa: E402
from export_transformer import load_model         # noqa: E402

FLIP = torch.tensor([0, 3, 4, 1, 2])              # own <-> opponent pieces


def child_tokens(tok, frm, to):
    """tokens [32] of the mover's view, a simple move from -> to: the position after it, from the opponent's view"""
    c = tok.clone()
    p = c[frm].item()
    c[frm] = 0
    c[to] = 2 if (p == 1 and to < 4) else p        # own men move towards squares 0..3 and are crowned there
    return FLIP[c.flip(0)]


@torch.no_grad()
def run(nets, path, dev):
    models = []
    for n in nets:
        m, _, _ = load_model(n)
        models.append(m.to(dev).eval())
    tot = {n: [0.0, 0.0, 0] for n in nets}
    for _, _, x, q, msk in T.make_loader(path, 100, 0, False, dev):
        tok = T.tokens_from_inputs(x).cpu()
        q, msk = T.enc_to_ft(q, 0.0), T.enc_to_ft(msk, False)
        keep = msk.sum(1) >= 2
        for i in torch.nonzero(keep).view(-1).tolist():
            moves = torch.nonzero(msk[i]).view(-1)
            kids = torch.stack([child_tokens(tok[i], int(mv) // 32, int(mv) % 32) for mv in moves]).to(dev)
            sc = q[i, moves].clamp(-500, 500)
            best = sc.max()
            for n, m in zip(nets, models):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pl, vl = m(torch.cat([tok[i:i + 1].to(dev), kids]))
                v_pick = int(vl[1:].float().view(-1).argmin())           # the opponent's worst position
                p_pick = int(pl[0].float()[moves].argmax())
                t = tot[n]
                t[0] += float(best - sc[v_pick]); t[1] += float(best - sc[p_pick]); t[2] += 1
    for n in nets:
        a, b, c = tot[n]
        print(f"{os.path.basename(path)}  {n}: positions {c:,}  value-only regret {a / c:.2f}  policy regret {b / c:.2f}",
              flush=True)


if __name__ == "__main__":
    i = sys.argv.index("--")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in sys.argv[i + 1:]:
        run(sys.argv[1:i], path, dev)
