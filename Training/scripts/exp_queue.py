#!/usr/bin/env python3
"""Runs a list of search experiments as two-stage SPRTs with tablebase adjudication.

    exp_queue.py ENGINE JOBS OUTDIR [--base KEY=VAL ...] [--time MS] [--threads N]

JOBS: one job per line "name group KEY=VAL [KEY=VAL ...]" ('#' comments). Engine 1 gets
base + accepted + the job's options, engine 2 base + accepted. Stage 1 is an SPRT [0, 3];
H0 with an Elo estimate >= +1.0 is retested once at [0, 2], which decides. Jobs with the
same group (not "-") are variants of one idea: all are run against the same baseline, and
when the group is complete only the H1 variant with the highest Elo is accepted.
OUTDIR: logs/<name>_s1.log, _s2.log, results.csv, summary.txt, accepted.txt (options
accepted so far, read again on the next start, so several job files can follow each other).
Jobs whose name is already in results.csv are skipped (resumable).
"""
import argparse, csv, os, re, subprocess, time

ROOT = "/home/leaguerobin/DarkHorse"
BUILD = os.path.join(ROOT, "cmake-build-debug")
TB = os.path.join(ROOT, "Training", "TableBases", "kr_wld8")


def train_running():
    return subprocess.run(["pgrep", "-x", "Train"], capture_output=True).returncode == 0


def result(log):
    text = open(log, errors="ignore").read()
    dec = "H1" if "H1 accepted" in text else "H0" if "H0 accepted" in text else "none"
    m = re.findall(r"Final: games (\d+).*?Elo ([+-][\d.]+) \+- ([\d.]+)", text)
    games, elo, err = (int(m[-1][0]), float(m[-1][1]), float(m[-1][2])) if m else (0, 0.0, 0.0)
    return dec, games, elo, err


def run(a, log, bounds, opts1, opts2):
    while train_running():      # never two matches at once
        time.sleep(20)
    cmd = ["./Train", "--match", "--engines", a.engine, a.engine, "--time", str(a.time), str(a.time),
           "--threads", str(a.threads), "--book", "../Training/Positions/mixed_40_100.book",
           "--sprt", str(bounds[0]), str(bounds[1]), "--tb_path", TB, "--tb_pieces", "8"]
    if opts1:
        cmd += ["--opts1"] + opts1
    if opts2:
        cmd += ["--opts2"] + opts2
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=BUILD, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return result(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine"); ap.add_argument("jobs"); ap.add_argument("outdir")
    ap.add_argument("--base", nargs="*", default=[])
    ap.add_argument("--time", type=int, default=20)
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.outdir, "logs"), exist_ok=True)
    res_path, acc_path = os.path.join(a.outdir, "results.csv"), os.path.join(a.outdir, "accepted.txt")
    done = {}
    if os.path.exists(res_path):
        for r in csv.DictReader(open(res_path)):
            done[r["name"]] = r
    else:
        open(res_path, "w").write("time,name,group,opts,stage,bounds,verdict,elo,err,games,base,accepted_before\n")
    accepted = open(acc_path).read().split() if os.path.exists(acc_path) else []
    summary = open(os.path.join(a.outdir, "summary.txt"), "a", buffering=1)
    jobs = []
    for line in open(a.jobs):
        line = line.split("#")[0].strip()
        if line:
            name, group, *opts = line.split()
            jobs.append((name, group, opts))   # options after a "|" go to engine 2
    pending_group = {}          # group -> [(elo, opts, name)] of H1 variants

    def close_group(g):
        wins = pending_group.pop(g, [])
        if wins:
            elo, opts, name = max(wins)
            accepted.extend(opts)
            open(acc_path, "w").write(" ".join(accepted) + "\n")
            summary.write(f"  group {g}: accepted {name} ({' '.join(opts)})\n")

    for i, (name, group, opts) in enumerate(jobs):
        if name not in done:
            base = a.base + accepted
            opts2 = opts[opts.index("|") + 1:] if "|" in opts else []
            opts = opts[:opts.index("|")] if "|" in opts else opts
            log = os.path.join(a.outdir, "logs", f"{name}_s1.log")
            dec, games, elo, err = run(a, log, (0, 3), base + opts, base + opts2)
            rows = [("1", "0..3", dec, elo, err, games)]
            text = f"{name} [{' '.join(opts)}]: {dec} {elo:+.1f} +- {err:.1f} ({games} games)"
            if dec == "H0" and elo >= 1.0:
                log2 = os.path.join(a.outdir, "logs", f"{name}_s2.log")
                dec, games, elo, err = run(a, log2, (0, 2), base + opts, base + opts2)
                rows.append(("2", "0..2", dec, elo, err, games))
                text += f"; stage 2 [0,2]: {dec} {elo:+.1f} +- {err:.1f} ({games} games)"
            with open(res_path, "a") as f:
                for st, b, d, e, er, g in rows:
                    f.write(f"{time.strftime('%F %T')},{name},{group},{' '.join(opts)},{st},{b},{d},{e},{er},{g},{' '.join(a.base)},{' '.join(accepted)}\n")
            summary.write(text + (" -> H1" if dec == "H1" else " -> rejected") + "\n")
            if dec == "H1":
                if group == "-":
                    accepted.extend(opts)
                    open(acc_path, "w").write(" ".join(accepted) + "\n")
                else:
                    pending_group.setdefault(group, []).append((elo, opts, name))
        last_of_group = group != "-" and not any(g == group for _, g, _ in jobs[i + 1:])
        if last_of_group:
            close_group(group)
    summary.write(f"QUEUE DONE ({os.path.basename(a.jobs)}), accepted so far: {' '.join(accepted) or '(none)'}\n")


if __name__ == "__main__":
    main()
