#!/usr/bin/env python3
"""Quick status reports for the Claude Code commands /datarun, /vast, /runs, /sprt, /upload.

    python3 scripts/dh_status.py datarun|vast|runs|sprt|upload

The Vast machine is read from exp_logs/vast_conn ("HOST PORT"), key ~/.ssh/vast_ed25519.
Read-only: nothing is started or changed.
"""
import json
import os
import re
import subprocess
import sys
import time

T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(T)
RUN = "/mnt/c/TrainingData/vrun"
MOVED = os.path.join(ROOT, "TrainingData", "vrun_moved")
R = "/root/DarkHorse/Training"
BANNER = ("Welcome to vast.ai", "Have fun!", "AI agents:")


def conn():
    try:
        host, port = open(os.path.join(T, "exp_logs", "vast_conn")).read().split()[:2]
        return host, port
    except (OSError, ValueError):
        return None, None


def ssh(cmd, timeout=40):
    host, port = conn()
    if not host:
        return None
    try:
        p = subprocess.run(["ssh", "-i", os.path.expanduser("~/.ssh/vast_ed25519"), "-o", "IdentitiesOnly=yes",
                            "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", port, f"root@{host}", cmd],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode == 255:
        return None
    return "\n".join(l for l in p.stdout.splitlines() if not l.startswith(BANNER))


def tail(path, n=1):
    try:
        with open(path, errors="ignore") as f:
            return f.read().splitlines()[-n:]
    except OSError:
        return []


def unreachable():
    host, port = conn()
    print(f"**Vast machine {host}:{port} is not reachable** (stopped, outbid or destroyed).")


def current_run():
    """the data run the control page shows (Training/data_run_dir), else the 4B run"""
    try:
        return open(os.path.join(ROOT, "Training", "data_run_dir")).read().split("\n")[0].strip() or RUN
    except OSError:
        return RUN


def datarun():
    run = current_run()
    relabel = os.path.exists(os.path.join(run, ".kind"))
    print(f"## Data run ({'relabelling of the 4B set' if relabel else '4B rescoring'})\n```")
    try:
        print("\n".join(open(os.path.join(run, "STATUS.txt")).read().splitlines()[:10 if relabel else 8]))
    except OSError:
        print("STATUS.txt not readable")
    print("```")
    if relabel:
        st = os.statvfs(run)
        print(f"\nFree on the Linux disk: {st.f_bavail * st.f_frsize / 1e9:.0f} GB")
        return
    fm = tail(os.path.join(MOVED, "final_merge.log"), 2)
    if fm:
        print("Final merge (Linux disk): " + " / ".join(fm))
    st = os.statvfs("/mnt/c")
    print(f"\nFree on C: {st.f_bavail * st.f_frsize / 1e9:.0f} GB")


QUEUE = f"python3 -c \"import json; q=json.load(open('{R}/job_queue.json')); print(json.dumps(q if isinstance(q, list) else q.get('jobs', [])))\""


def queue():
    out = ssh(QUEUE)
    if out is None:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return []


def vast():
    host, port = conn()
    info = ssh("uptime -p; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; "
               "df -h / | tail -1 | awk '{print $4\" free\"}'")
    if info is None:
        unreachable()
    else:
        up, gpu, disk = (info.strip().splitlines() + ["", "", ""])[:3]
        print(f"## Vast machine {host}:{port}\nup: {up.replace('up ', '')} · GPU: {gpu} · disk: {disk}")
        q = queue() or []
        run = [j for j in q if j.get("state") == "running"]
        for j in run:
            log = f"{R}/exp_logs/{j['name']}.log" if j.get("kind") == "train" else None
            print(f"\n**Running:** {j.get('kind')} `{j['name']}`")
            if log:
                out = ssh(f"grep -a 'done:' {log} | tail -1 | cut -c1-170; grep -a ' step ' {log} | tail -1 | cut -c1-80") or ""
                for l in out.strip().splitlines():
                    print(f"  {l}")
        waiting = [j["name"] for j in q if j.get("state") == "queued"]
        print(f"\n**Queued ({len(waiting)}):** " + (", ".join(waiting) if waiting else "nothing"))
    print("\nSync: " + (tail(os.path.join(T, "exp_logs", "vast_sync.log"), 1) or ["no copies yet"])[0][:160])
    print("Watcher: " + (tail(os.path.join(T, "exp_logs", "vast_watch.log"), 1) or ["not started"])[0][:120])


def short_extra(extra):
    s = " ".join(extra) if isinstance(extra, list) else (extra or "")
    for x in ("--ft8", "--residual", "--res-buckets 8", "--avg"):
        s = s.replace(x, "")
    return re.sub(r"\s+", " ", s).strip() or "-"


def runs():
    """all training experiments: a local registry (exp_logs/vast_runs.json) merged with the current machine's
    queue; results from the logs the sync copied to this PC (vast_sync/exp_logs), else from the machine"""
    regf = os.path.join(T, "exp_logs", "vast_runs.json")
    try:
        reg = json.load(open(regf))
    except (OSError, ValueError):
        reg = {}
    q = queue()
    if q is None:
        print("(Vast machine not reachable: registry and local copies only)\n")
    else:
        for j in q:
            if j.get("kind") == "train":
                reg[j["name"]] = {k: j.get(k) for k in ("name", "kind", "state", "lr", "epochs", "extra")}
        json.dump(reg, open(regf, "w"), indent=1)
    def last_done(name):
        d = [l for l in tail(os.path.join(T, "vast_sync", "exp_logs", name + ".log"), 400) if "done:" in l]
        return d[-1] if d else ""
    print("| Run | State | lr | Epochs | Options (besides ft8/residual 8/avg) | Epochs done | EMA | SWA |")
    print("|---|---|---|---|---|---|---|---|")
    for j in reg.values():
        d = last_done(j["name"])
        ep = re.search(r"epoch (\d+) done", d)
        ema = re.search(r"ema ([\d.]+)", d)
        swa = re.search(r"swa ([\d.]+)", d)
        print(f"| {j['name']} | {j['state']} | {j.get('lr') or ''} | {j.get('epochs') or ''} | {short_extra(j.get('extra'))} | "
              f"{int(ep.group(1)) + 1 if ep else '-'} | {ema.group(1) if ema else '-'} | {swa.group(1) if swa else '-'} |")
    print("\nNote: runs with --min-pieces 9 have a total validation loss distorted by the <= 8-piece positions;"
          " compare them on 9+ positions (exp_logs/vast_tb/compare_*.txt).")


def sprt():
    out = ssh(f"cd {R}; for f in $(ls -t *_sprt_*.log 2>/dev/null | head -8); do "
              f"r=$(grep -a 'H0 accepted\\|H1 accepted' $f | tail -1); g=$(grep -a '^games' $f | tail -1 | cut -c1-150); "
              f"echo \"$f|$r|$g\"; done; ps -eo args | grep -c '[T]rain --match'")
    if out is None:
        unreachable()
        return
    lines = out.strip().splitlines()
    running = lines[-1].strip() if lines else "0"
    print(f"## SPRTs on the Vast machine (match tool running: {'yes' if running != '0' else 'no'})\n")
    print("| SPRT | Result | Last state |")
    print("|---|---|---|")
    for l in lines[:-1]:
        f, r, g = (l.split("|") + ["", ""])[:3]
        m = re.search(r"(H[01]) accepted \(elo0=([-\d.]+) elo1=([-\d.]+)\)", r)
        res = f"**{m.group(1)}** [{float(m.group(2)):g}, {float(m.group(3)):g}]" if m else "running / stopped"
        st = re.search(r"games (\d+).*?Elo ([+-][\d.]+ \+- [\d.]+).*?LLR ([-\d.]+)", g)
        print(f"| {f.replace('_sprt_20ms.log', '')} | {res} | " + (f"{st.group(1)} games, Elo {st.group(2)}, LLR {st.group(3)}" if st else g) + " |")


def upload():
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    up = [l for l in ps if re.match(r"^(rsync|scp)\b", l) and "@" in l]
    out = ssh("cd /root/DarkHorse/TrainingData 2>/dev/null && ls -la --time-style=+%H:%M . | awk 'NR>3 {print $5, $7}'")
    if out is None:
        unreachable()
        return
    def sizes():
        o = ssh("cd /root/DarkHorse/TrainingData 2>/dev/null && du -sb . | cut -f1") or "0"
        return int(o.strip().splitlines()[-1] or 0)
    a = sizes(); time.sleep(15); b = sizes()
    print(f"## Upload to the Vast machine\nUpload processes on this PC: {len(up)}")
    for l in up:
        src = [x for x in l.split() if x.startswith("/home/") or x.startswith("/mnt/")]
        for s in src:
            try:
                print(f"  {os.path.basename(s)}: {os.path.getsize(s) / 1e9:.2f} GB locally")
            except OSError:
                pass
    print(f"\nTrainingData on the machine now: {b / 1e9:.2f} GB, rate {(b - a) / 15 / 1e6:.2f} MB/s (measured over 15 s)")
    print("```\n" + out.strip() + "\n```")


if __name__ == "__main__":
    {"datarun": datarun, "vast": vast, "runs": runs, "sprt": sprt, "upload": upload}[sys.argv[1]]()
