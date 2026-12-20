#!/usr/bin/env python3
"""deep_check.py: the rehearsal nets on the deep-label sets (owner, 2026-12-20). new.val carries the November labels
the old 8 x 512 was trained on, so its regret favours the old net; these sets have labels from far deeper searches
that no net was trained on:
  deep40k      40,000 new.val positions, 50k nodes per move
  deep40k_rv   40,000 positions of the relabelling's validation set, 50k nodes per move
  19+          1,000 quiet positions with >= 19 pieces, 200k nodes per move
  13-16        1,000 quiet positions with 13-16 pieces, 200k nodes per move
Results (regret, top-1, value loss per set) go to exp_logs/rehearsal/deep.json, which reh_page.py puts on the page.

  deep_check.py NAME CHECKPOINT       one net (a train_transformer.py checkpoint or a {'model', 'step', 'args'} file)
  deep_check.py auto PORT HOST [H]    every H hours (default 4): pull the main run's EMA (ema.pt) and, when they
                                      exist, the decay branches' final weights, and check them; runs until killed

Run it through gpu_cap.py (local GPU limit); one net at a time (~1 minute each on the 3060 Ti)."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.abspath(os.path.join(TR, "..", "TrainingData"))
OUT = os.path.join(TR, "exp_logs", "rehearsal", "deep.json")
PULL = os.path.join(TR, "Networks", "reh8x512_pull")
SETS = [("deep40k", f"{DATA}/polcheck/deep40k.pol1"), ("deep40k_rv", f"{DATA}/polcheck/deep40k_rv.pol1"),
        ("19+", f"{DATA}/labeldepth/full19.n200000.pol1"), ("13-16", f"{DATA}/labeldepth/mid13.n200000.pol1")]
REMOTE = "/workspace/dh/DarkHorse/Training/Networks"


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(d):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, OUT)


def check(name, ckpt, note=""):
    import torch
    sys.path.insert(0, TR); sys.path.insert(0, os.path.join(TR, "scripts"))
    import train_transformer as T
    from export_transformer import load_model
    m, _, ck = load_model(ckpt)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = m.to(dev)
    res = {}
    for set_name, path in SETS:
        r = T.evaluate(m, T.make_loader(path, 100, 0, False, dev), dev, {}, 0)["transformer"]
        res[set_name] = dict(regret=r["regret"], top1=r["top1 tie10"], value=r["value loss"], blunder=r["blunder"])
    step = ck.get("step") if isinstance(ck, dict) else None
    d = load()
    d[name] = dict(step=step, note=note, at=time.strftime("%Y-%m-%d %H:%M"), sets=res)
    save(d)
    del m
    torch.cuda.empty_cache()
    print(time.strftime("%F %T"), name, step, {k: round(v["regret"], 2) for k, v in res.items()}, flush=True)


def ssh(port, host):
    return ["ssh", "-i", os.path.expanduser("~/.ssh/vast_ed25519"), "-o", "BatchMode=yes", "-o", "LogLevel=ERROR",
            "-o", "ConnectTimeout=30", "-p", port, f"root@{host}"]


def pull(port, host, remote, local):
    """a checkpoint's model weights (training checkpoints hold the optimiser too: 1.3 GB; the slim copy 110 MB)"""
    cmd = (f"[ -f {remote} ] && /venv/main/bin/python -c \"import torch,io,sys; c=torch.load('{remote}',"
           f"map_location='cpu',weights_only=False); b=io.BytesIO(); torch.save({{'model':c['model'],'step':c['step'],"
           f"'args':c['args'],'averaged':c.get('averaged')}},b); sys.stdout.buffer.write(b.getvalue())\"")
    r = subprocess.run(ssh(port, host) + [cmd], capture_output=True, timeout=1800)
    if r.returncode or len(r.stdout) < 1_000_000:
        return False
    with open(local + ".tmp", "wb") as f:
        f.write(r.stdout)
    os.replace(local + ".tmp", local)
    return True


def auto(port, host, hours):
    os.makedirs(PULL, exist_ok=True)
    while True:
        try:
            if pull(port, host, f"{REMOTE}/reh8x512_tf_ckpt/ema.pt", f"{PULL}/deep_ema.pt"):
                import torch
                st = torch.load(f"{PULL}/deep_ema.pt", map_location="cpu", weights_only=False)["step"]
                check(f"main EMA {st // 1000}k", f"{PULL}/deep_ema.pt", "main run, EMA, constant lr")
            for b in ("b3", "b4", "b5"):     # decay branches: their final trained weights, once each
                key = f"decayed {b}"
                if key in load():
                    continue
                done = subprocess.run(ssh(port, host) + [f"tail -3 /workspace/dh/DarkHorse/Training/exp_logs/reh8x512_{b}.log 2>/dev/null | grep -c '^done$'"],
                                      capture_output=True, text=True, timeout=120).stdout.strip()
                if done == "1" and pull(port, host, f"{REMOTE}/reh8x512_{b}_tf_ckpt/last.pt", f"{PULL}/deep_{b}.pt"):
                    check(key, f"{PULL}/deep_{b}.pt", f"decay branch {b}, final trained weights")
        except Exception as e:    # keep running through connection drops
            print(time.strftime("%F %T"), "error:", e, flush=True)
        time.sleep(hours * 3600)


if __name__ == "__main__":
    if sys.argv[1] == "auto":
        auto(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 4.0)
    else:
        check(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
