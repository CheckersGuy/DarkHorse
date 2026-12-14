#!/usr/bin/env python3
"""Writes a human-readable status file for a local data run (local_run.sh), once a minute.

    run_status.py --run-dir DIR [--interval 60] [--once]

DIR/STATUS.txt (also readable from Windows, e.g. C:\\TrainingData\\vrun\\STATUS.txt):
state, phase, positions generated / rescored so far, speed over the last hour and an
estimated finish time. Exits when the pipeline is gone (after writing a final status).

The same data also goes to DIR/status.js (window.DH_STATUS = {...}); control_server.py reads it
and serves the web page (http://localhost:8765).
"""
import json
import shutil
import argparse
import glob
import os
import re
import struct
import time


def fmt(n):
    return f"{int(n):,}"


def pol1_count(path):
    try:
        with open(path, "rb") as f:
            magic, n = struct.unpack("<IQ", f.read(12))
        return n if magic == 0x504F4C31 else 0
    except (OSError, struct.error):
        return 0


def size(path, rec):
    try:
        return os.path.getsize(path) // rec
    except OSError:
        return 0


def when(t):
    """absolute date, e.g. 'Mon 01.12. 14:30'"""
    return time.strftime("%a %d.%m. %H:%M", time.localtime(t))


def alive(run_dir):
    try:
        g = int(open(os.path.join(run_dir, ".pgid")).read())
        os.killpg(g, 0)
        return True
    except (OSError, ValueError, ProcessLookupError):
        return False


PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_status.html")


def install_page(d):
    """copy the static page into the run dir when it is missing or outdated"""
    dst = os.path.join(d, "index.html")
    try:
        if not os.path.exists(dst) or open(PAGE, "rb").read() != open(dst, "rb").read():
            shutil.copyfile(PAGE, dst)
    except OSError:
        pass


def piece_table(d):
    """finished generation pieces: start/end time, wall time, games' raw positions, duplicates"""
    log = os.path.join(d, "pipeline.log")
    starts, stats, rows = {}, {}, []
    last = None
    try:
        for line in open(log, errors="ignore"):
            m = re.match(r"(\S+ \S+) piece (\d+)/(\d+):", line)
            if m:
                last = int(m.group(2))
                starts[last] = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
                continue
            m = re.search(r"total of (\d+); written (\d+), skipped (\d+)", line)
            if m and last is not None:
                stats[last] = tuple(int(x) for x in m.groups())
    except OSError:
        return rows
    pieces = os.path.join(d, "gen.samples.pieces")
    for k in sorted(stats):
        f = os.path.join(pieces, f"piece{k}.samples")
        end = os.path.getmtime(f) if os.path.exists(f) else None
        total, written, skipped = stats[k]
        st = starts.get(k)
        rows.append(dict(piece=k, start=st, end=end,
                         minutes=(end - st) / 60 if end and st else None,
                         total=total, written=written, skipped=skipped,
                         dup_pct=100 * skipped / total if total else 0))
    return rows


def throttle_info(d):
    info = {}
    try:
        t = open(os.path.join(d, "throttle.state")).read().strip()
        info["raw"] = t
        for key in ("windows", "wsl", "other", "gpu3d"):
            m = re.search(key + r" (\d+) %", t)
            if m:
                info[key] = int(m.group(1))
        m = re.search(r"-> (\d+)/(\d+)", t)
        if m:
            info["active"], info["max"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"\(([^)]*)\)\s*$", t)
        info["reason"] = m.group(1) if m else ""
    except OSError:
        pass
    try:
        info["events"] = [l.rstrip() for l in open(os.path.join(d, "throttle.log"), errors="ignore")
                          if l.strip()][-8:]
    except OSError:
        info["events"] = []
    return info


def clean_tail(path, n=30):
    """last n lines of a log; progress lines (\\r) collapsed to their latest state, ANSI codes removed"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max(60000, n * 200)))
            text = f.read().decode(errors="ignore")
    except (OSError, TypeError):
        return []
    lines = [l.split("\r")[-1] for l in text.split("\n")]
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", l).rstrip() for l in lines if l.strip()]
    return lines[-n:]


def log_tail(path, n=8):
    try:
        return [l.rstrip() for l in open(path, errors="ignore") if l.strip()][-n:]
    except OSError:
        return []


# ---------- SPRT / SPSA jobs (one tab each on the page) ----------
GAMES_RE = re.compile(r"games\s+(\d+)\s+W-L-D\s+(\d+)-(\d+)-(\d+)\s+penta \[([\d ]+)\]\s+"
                      r"Elo\s+([-+]?[\d.]+)\s+\+-\s+([\d.]+)\s+LLR\s+([-+]?[\d.]+)\s+\[([-\d.]+),\s*([-\d.]+)\]")


def processes():
    """(pid, argv, cwd, stdout path) of all processes we can read"""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")[:-1]
            argv = [a.decode(errors="replace") for a in argv]
            cwd = os.readlink(f"/proc/{pid}/cwd")
            try:
                stdout = os.readlink(f"/proc/{pid}/fd/1")
            except OSError:
                stdout = ""
            out.append((int(pid), argv, cwd, stdout))
        except OSError:
            continue
    return out


def opt(argv, name, n=1):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1:i + 1 + n]
        return v[0] if n == 1 and v else v
    return None


def opts_after(argv, name):
    """values after --opts1 up to the next --option"""
    if name not in argv:
        return []
    v = []
    for a in argv[argv.index(name) + 1:]:
        if a.startswith("--"):
            break
        v.append(a)
    return v


def thin(rows, n=400):
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)] + [rows[-1]]


def sprt_info(pid, argv, cwd, logp, start):
    j = dict(kind="sprt", id=f"sprt-{pid}", pid=pid, log=logp, started=start,
             engines=opt(argv, "--engines", 2), time=opt(argv, "--time", 2),
             nodes=None, threads=opt(argv, "--threads"), book=os.path.basename(opt(argv, "--book") or ""),
             bounds=opt(argv, "--sprt", 2), opts1=opts_after(argv, "--opts1"), opts2=opts_after(argv, "--opts2"),
             history=[], last=None, result=None)
    j["name"] = os.path.basename(logp).replace(".log", "") if logp else f"SPRT {pid}"
    try:
        for line in open(logp, errors="ignore"):
            m = GAMES_RE.search(line)
            if m:
                g = m.groups()
                j["last"] = dict(games=int(g[0]), w=int(g[1]), l=int(g[2]), d=int(g[3]),
                                 penta=[int(x) for x in g[4].split()], elo=float(g[5]), err=float(g[6]),
                                 llr=float(g[7]), lo=float(g[8]), hi=float(g[9]))
                j["history"].append([int(g[0]), float(g[5]), float(g[6]), float(g[7])])
                if line.startswith("Final"):
                    j["result"] = "H1" if float(g[7]) >= float(g[9]) else "H0" if float(g[7]) <= float(g[8]) else "stopped"
    except (OSError, TypeError):
        pass
    j["history"] = thin(j["history"])
    j["log_tail"] = [l for l in clean_tail(logp, 400) if not l.startswith("games ")][-15:] + \
        [l for l in clean_tail(logp, 5) if l.startswith("games ") or l.startswith("Final")][-3:]
    return j


def spsa_info(pid, argv, cwd, outp, start):
    path = lambda x: x if not x or os.path.isabs(x) else os.path.join(cwd, x)
    statep, logp = path(opt(argv, "--state")), path(opt(argv, "--log"))
    j = dict(kind="spsa", id=f"spsa-{pid}", pid=pid, started=start, engine=opt(argv, "--engine"),
             iterations=int(opt(argv, "--iterations") or 0), time=opt(argv, "--time"),
             threads=opt(argv, "--threads"), extra=opts_after(argv, "--extra"),
             state=statep, logfile=logp, out=outp, params=[], k=0, totals={}, eta_min=None, elapsed_min=None)
    j["name"] = os.path.basename(statep or "").replace("_state.json", "") or f"SPSA {pid}"
    try:
        st = json.load(open(statep))
        j["k"], j["totals"] = st["k"], st["totals"]
        j["book"] = os.path.basename(st.get("args", {}).get("book", "") or "")
        for p, t in zip(st["params"], st["theta"]):
            if p.get("tune") and p["c_end"] > 0:
                j["params"].append(dict(name=p["name"], default=p["default"], min=p["min"], max=p["max"],
                                        c_end=p["c_end"], value=t, hist=[]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    # trajectories from the log csv (thinned)
    try:
        rows = open(logp).read().splitlines()
        head = rows[0].split(",")
        idx = {n: i for i, n in enumerate(head)}
        body = thin(rows[1:], 150)
        for p in j["params"]:
            i = idx.get(p["name"])
            if i is not None:
                p["hist"] = [[int(r.split(",")[0]), round(float(r.split(",")[i]), 3)] for r in body if r]
    except (OSError, ValueError, IndexError, TypeError):
        pass
    try:
        tail = open(outp, errors="ignore").read()[-20000:]
        m = list(re.finditer(r"elapsed ([\d.]+) min\s+eta ([\d.]+) min", tail))
        if m:
            j["elapsed_min"], j["eta_min"] = float(m[-1].group(1)), float(m[-1].group(2))
        j["finished"] = "Tuned values:" in tail
    except (OSError, TypeError):
        pass
    j["log_tail"] = [l[:400] for l in clean_tail(outp, 30)]
    if j.get("finished"):
        try:
            t = open(outp, errors="ignore").read()
            j["tuned_text"] = t[t.index("Tuned values:"):][:20000]
        except (OSError, ValueError):
            pass
    return j


TRAIN_SCRIPTS = ("train_policy.py", "train_value.py", "train_mlh.py")   # train_mlh.py: moves-left net (shown as a value-type net)


def train_args(argv):
    """the training options of a train_policy.py / train_value.py command line"""
    script = next((os.path.basename(a) for a in argv if os.path.basename(a) in TRAIN_SCRIPTS), "")
    a = dict(net="policy" if script == "train_policy.py" else "value", resume="--resume" in argv)
    for k in ("--train", "--train-limit", "--buckets", "--val", "--l1", "--max-epochs", "--run", "--lr", "--schedule", "--warmup",
              "--label-mode", "--temperature", "--batch-size", "--optimizer"):
        v = opt(argv, k)
        if v is not None:
            a[k[2:].replace("-", "_")] = v
    return a


def train_info(pid, argv, cwd, logp, start):
    a = train_args(argv)
    j = dict(kind="train", id=f"train-{pid}", pid=pid, started=start, log=logp, args=a, argv=argv[1:],
             net=a["net"], max_epochs=int(a.get("max_epochs") or (30 if a["net"] == "policy" else 15)),
             epochs=[], step=None, run_full=None, positions=None, quants=0, last_quant=None,
             train_loss=[])   # [[epoch position (epoch + fraction), mean training loss], ...]
    j["name"] = a.get("run") or (f"{a['net']}{a.get('l1', '')}")
    try:
        text = open(logp, errors="ignore").read().replace("\r", "\n")
    except (OSError, TypeError):
        text = ""
    for line in text.split("\n"):
        m = re.match(r"epoch (\d+) done: (\d+) batches in (\d+) s \(([\d.]+) it/s\).*val/loss ([\d.]+)", line)
        if m:
            e = [int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5))]
            j["epochs"] = [x for x in j["epochs"] if x[0] != e[0]] + [e]
            continue
        m = re.match(r"epoch (\d+) step (\d+)/(\d+)\s+([\d.]+) it/s(?:\s+loss ([-\d.eE+]+))?", line)
        if m:
            j["step"] = [int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))]
            if m.group(5):
                x = round(int(m.group(1)) + int(m.group(2)) / int(m.group(3)), 5)
                # a resumed run repeats steps: the later line replaces the earlier one
                j["train_loss"] = [p for p in j["train_loss"] if p[0] < x] + [[x, float(m.group(5))]]
            continue
        m = re.match(r"run (\S+): ([\d,]+) training positions from (\S+)", line)
        if m:
            j["run_full"], j["positions"] = m.group(1), int(m.group(2).replace(",", ""))
    if len(j["train_loss"]) > 1500:   # long runs: at most ~1500 points for the page
        k = -(-len(j["train_loss"]) // 1500)
        j["train_loss"] = j["train_loss"][::k] + ([j["train_loss"][-1]] if (len(j["train_loss"]) - 1) % k else [])
    if j["step"] and j["epochs"] and j["step"][0] <= j["epochs"][-1][0]:
        j["step"] = None  # progress line older than the last finished epoch
    if j["run_full"]:
        q = glob.glob(os.path.join(cwd or ".", "Networks", j["run_full"] + "_*.quant"))
        q = [x for x in q if re.search(r"_(\d+)\.quant$", x)]
        j["quants"] = len(q)
        if q:
            j["last_quant"] = max(q, key=lambda x: int(re.search(r"_(\d+)\.quant$", x).group(1)))
    # remaining time: batches left at the speed of the last epochs (or the current step rate)
    if j["epochs"]:
        nb = j["epochs"][-1][1]
        done_ep = j["epochs"][-1][0] + 1
        rate = sum(e[3] for e in j["epochs"][-3:]) / len(j["epochs"][-3:])
        cur = j["step"][1] if j["step"] else 0
        left = (j["max_epochs"] - done_ep) * nb - cur
        sec_per_epoch_extra = sum(e[2] - e[1] / e[3] for e in j["epochs"][-3:]) / len(j["epochs"][-3:])  # validation
        j["eta_min"] = max(0, left / rate + (j["max_epochs"] - done_ep) * sec_per_epoch_extra) / 60
    elif j["step"] and j["step"][3] > 0:
        # first epoch still running: the current speed (validation time not known yet)
        ep, cur, nb, rate = j["step"]
        j["eta_min"] = max(0, (j["max_epochs"] - ep) * nb - cur) / rate / 60
    j["log_tail"] = [l for l in clean_tail(logp, 60) if "UserWarning" not in l and "_C._set_float32" not in l][-25:]
    return j


def proc_start(pid):
    try:
        return os.stat(f"/proc/{pid}").st_mtime
    except OSError:
        return None


def collect_jobs(known):
    """running SPRTs and SPSA runs; finished ones stay listed for 12 h (marked finished)"""
    now = time.time()
    seen = set()
    for pid, argv, cwd, stdout in processes():
        name = os.path.basename(argv[0]) if argv else ""
        if name == "Train" and "--match" in argv and "--sprt" in argv:
            logp = stdout if stdout.endswith(".log") else ""
            j = sprt_info(pid, argv, cwd, logp, known.get(f"sprt-{pid}", {}).get("started") or proc_start(pid))
        elif any(os.path.basename(a) in TRAIN_SCRIPTS for a in argv[:3]):
            j = train_info(pid, argv, cwd, stdout, known.get(f"train-{pid}", {}).get("started") or proc_start(pid))
        elif any(a.endswith("spsa.py") for a in argv[:3]):
            j = spsa_info(pid, argv, cwd, stdout, known.get(f"spsa-{pid}", {}).get("started") or proc_start(pid))
        else:
            continue
        j["running"], j["seen"] = True, now
        if j["kind"] == "sprt" and j.get("last"):
            smp = [x for x in known.get(j["id"], {}).get("samples", []) if now - x[0] <= 7200]
            if not smp or smp[-1][1] != j["last"]["games"]:
                smp.append([now, j["last"]["games"], j["last"]["llr"]])
            j["samples"] = smp
            win = [x for x in smp if now - x[0] <= 3600] or smp
            if len(win) >= 2 and win[-1][0] - win[0][0] >= 120:
                dg = win[-1][1] - win[0][1]
                j["games_per_hour"] = dg / ((win[-1][0] - win[0][0]) / 3600)
                # rough time to a decision: LLR drift per game since the start, extrapolated
                s_ = j["last"]
                drift = s_["llr"] / max(1, s_["games"])
                if abs(drift) > 1e-5 and j["games_per_hour"] > 0:
                    target = s_["hi"] if drift > 0 else s_["lo"]
                    games_left = max(0, (target - s_["llr"]) / drift)
                    j["eta_games"] = games_left
                    j["eta_min"] = 60 * games_left / j["games_per_hour"]
                    j["eta_towards"] = "H1" if drift > 0 else "H0"
        known[j["id"]] = j
        seen.add(j["id"])
    for jid, j in list(known.items()):
        if jid in seen:
            continue
        if j["running"]:  # just ended: read the final state once more
            j["running"], j["ended"] = False, now
            if j["kind"] == "train" and j.get("log"):
                upd = train_info(j["pid"], ["x"] + j["argv"], os.path.join(os.path.dirname(j["log"]), ".."), j["log"], j["started"])
                for k in ("epochs", "quants", "last_quant"):
                    j[k] = upd[k]
                j["step"] = None
            if j["kind"] == "sprt" and j.get("log"):
                upd = sprt_info(j["pid"], [], "", j["log"], j["started"])
                for k in ("last", "history", "result"):
                    j[k] = upd[k]
                j["result"] = j["result"] or "stopped"
        if now - j.get("ended", now) > 12 * 3600:
            del known[jid]
    return sorted(known.values(), key=lambda j: (not j["running"], -(j.get("started") or 0)))


def snapshot(d):
    s = {}
    try:
        s["total"], s["workers"] = (int(x) for x in open(os.path.join(d, ".args")).read().split())
    except (OSError, ValueError):
        s["total"], s["workers"] = 0, 0
    pieces = os.path.join(d, "gen.samples.pieces")
    piece_size = 50_000_000
    m = re.search(r"pieces of (\d+) positions", open(os.path.join(d, "pipeline.log"), errors="ignore").read()
                  if os.path.exists(os.path.join(d, "pipeline.log")) else "")
    if m:
        piece_size = int(m.group(1))
    finished = sorted(glob.glob(os.path.join(pieces, "piece*.samples")))
    used = glob.glob(os.path.join(pieces, "piece*.used"))
    current = glob.glob(os.path.join(pieces, "piece*.samples.tmp"))
    try:
        target_pieces = int(open(os.path.join(pieces, "pieces.target")).read())
    except (OSError, ValueError):
        target_pieces = 0
    s["pieces_done"] = len(finished) + len(used)
    s["piece_size"] = piece_size
    s["pieces_target"] = target_pieces
    s["generated"] = sum(size(f, 18) for f in finished) + len(used) * piece_size + \
        sum(size(f, 18) for f in current)
    s["unique"] = size(os.path.join(d, "gen.samples.acc"), 18)
    s["gen_file"] = size(os.path.join(d, "gen.samples"), 18)
    r = os.path.join(d, "rescore")
    s["rescoring"] = os.path.exists(os.path.join(r, "chunks.done")) or os.path.exists(os.path.join(r, "split.done"))
    try:
        s["chunks"] = int(open(os.path.join(r, "chunks.done")).read())
    except (OSError, ValueError):
        s["chunks"] = 0
    done = sorted(glob.glob(os.path.join(r, "data.c*.children.samples")))
    s["chunks_done"] = len(done)
    rescored = sum(pol1_count(f) for f in done)
    rescored += pol1_count(os.path.join(r, "val.children.samples"))
    # chunk in progress: partition files of the value-only rescoring (19 bytes per sample)
    rescored += sum(size(f, 19) for f in glob.glob(os.path.join(r, "*.tmp[0-9]*")))
    s["rescored"] = rescored
    s["train_ready"] = os.path.exists(os.path.join(r, "train.ready"))
    s["train_count"] = pol1_count(os.path.join(r, "train.children.samples")) if s["train_ready"] else 0
    return s


def collect(d, hist):
    """everything the status shows, as one dict (STATUS.txt and status.js are rendered from it)"""
    if run_kind(d) == "relabel":
        return collect_relabel(d, hist)
    now = time.time()
    try:
        active = open(os.path.join(d, ".active")).read().strip() or d
    except OSError:
        active = d
    segs = sorted(glob.glob(os.path.join(d, "seg*")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    s = snapshot(active)
    hist.append((now, s["generated"], s["rescored"]))
    hist[:] = [h for h in hist if now - h[0] <= 3600]
    run = alive(d)
    paused = os.path.exists(os.path.join(d, ".paused"))
    state = "PAUSED" if run and paused else "running" if run else "not running"
    base_ready = os.path.exists(os.path.join(d, "rescore", "train.ready"))
    pending = [p for p in segs if not os.path.exists(os.path.join(p, "merged"))]
    if base_ready and not pending:
        state = "FINISHED"
    thr = throttle_info(d)
    total = s["total"] or 1
    rate_g = rate_r = 0.0
    if len(hist) >= 2 and hist[-1][0] > hist[0][0]:
        dt = (hist[-1][0] - hist[0][0]) / 60
        rate_g = (hist[-1][1] - hist[0][1]) / dt
        rate_r = (hist[-1][2] - hist[0][2]) / dt
    # short-term speed: the samples of the last ~3 minutes (one sample per minute)
    rate_g3 = rate_r3 = None
    recent = [h for h in hist if now - h[0] <= 200]
    if len(recent) >= 2 and recent[-1][0] - recent[0][0] >= 100:
        dt3 = (recent[-1][0] - recent[0][0]) / 60
        rate_g3 = (recent[-1][1] - recent[0][1]) / dt3
        rate_r3 = (recent[-1][2] - recent[0][2]) / dt3
    base_n = pol1_count(os.path.join(d, "rescore", "train.children.samples")) if base_ready else 0
    st = dict(updated=now, run_dir=d, active=active, state=state, running=run, paused=paused,
              total=s["total"], workers=s["workers"], generated=s["generated"], unique=s["unique"],
              pieces_done=s["pieces_done"], pieces_target=s["pieces_target"], piece_size=s["piece_size"],
              rescoring=s["rescoring"], chunks=s["chunks"], chunks_done=s["chunks_done"],
              rescored=s["rescored"], base_n=base_n, rate_gen=rate_g, rate_rescore=rate_r,
              rate_gen_3m=rate_g3, rate_rescore_3m=rate_r3,
              hist_minutes=(hist[-1][0] - hist[0][0]) / 60 if len(hist) >= 2 else 0,
              throttle=thr, log=os.path.join(active, "pipeline.log"),
              log_tail=log_tail(os.path.join(active, "pipeline.log")),
              pieces=piece_table(active), segments=[])
    for p in segs:
        try:
            add = int(open(os.path.join(p, ".args")).read().split()[0])
        except (OSError, ValueError, IndexError):
            add = 0
        tag = "merged" if os.path.exists(os.path.join(p, "merged")) else \
              "running" if os.path.abspath(p) == os.path.abspath(active) else "queued"
        st["segments"].append(dict(name=os.path.basename(p), add=add, state=tag))
    # estimates
    st["phase"] = "finished" if state == "FINISHED" else "rescoring" if s["rescoring"] else "generation"
    if st["phase"] == "rescoring" and rate_r > 0:
        left = (total - s["rescored"]) / rate_r
        st["eta_rescore_h"] = left / 60
        st["finish_at"] = now + left * 60
    elif st["phase"] == "generation" and rate_g > 0:
        remaining = max(0, s["pieces_target"] * s["piece_size"] - s["generated"])
        if remaining:
            gen_min = remaining / rate_g
            # value rescoring at the measured local full speed (~850k/min), scaled by
            # how fast the generation currently runs compared with full speed
            # (~2.3M/min on 16 threads), plus ~1 h for dedup / merge / shuffle
            slow = min(1.0, rate_g / 2.3e6 * 16 / max(1, s["workers"]))
            res_min = total / (850_000 * max(0.05, slow)) + 60
            st["eta_gen_h"] = gen_min / 60
            st["eta_rescore_h"] = res_min / 60
            st["gen_done_at"] = now + gen_min * 60
            st["finish_at"] = now + (gen_min + res_min) * 60
    return st


def render_text(st):
    """STATUS.txt (format unchanged; other scripts grep the 'generated:' line)"""
    if st.get("kind") == "relabel":
        return render_relabel(st)
    thr, total = st["throttle"], st["total"] or 1
    adapt = ""
    if "active" in thr and st["running"] and not st["paused"]:
        game = ", game detected (GPU 3D)" if "game" in thr.get("raw", "") else ""
        adapt = f" (adaptive: {thr['active']} of {thr['max']} engines active, other programs {thr.get('other', 0)} % CPU{game})"
    lines = [f"DarkHorse value-data run      (updated {time.strftime('%F %T', time.localtime(st['updated']))})",
             f"state:      {st['state']}{adapt}"]
    if st["segments"]:
        lines.append("extensions: " + ", ".join(f"{g['name']} +{fmt(g['add'])} ({g['state']})" for g in st["segments"]))
    if st["active"] != st["run_dir"]:
        lines.append(f"now:        extension {os.path.basename(st['active'])}: "
                     f"{fmt(st['total'])} new positions (excluding the existing {fmt(st['base_n'])})")
    lines.append(f"target:     {fmt(st['total'])} positions (value-only, {st['workers']} workers)")
    if st["phase"] == "finished":
        lines.append(f"result:     {fmt(st['base_n'])} positions in rescore/train.children.samples")
    elif st["phase"] == "rescoring":
        lines.append(f"phase:      2/2 rescoring, chunk {st['chunks_done'] + 1} of {st['chunks']}")
        lines.append(f"rescored:   {fmt(st['rescored'])} of {fmt(total)} ({100 * st['rescored'] / total:.1f} %)")
        if st["rate_rescore"] > 0:
            lines.append(f"speed:      {st['rate_rescore'] / 1e3:,.0f}k positions/min (last hour)")
            lines.append(f"estimate:   rescoring done in ~{st['eta_rescore_h']:.1f} h of running time")
            lines.append(f"finished:   {when(st['finish_at'])}   (if it keeps running at this speed)")
    else:
        lines.append(f"phase:      1/2 generation, piece {min(st['pieces_done'] + 1, max(1, st['pieces_target']))} "
                     f"of {st['pieces_target']}")
        lines.append(f"generated:  {fmt(st['generated'])} positions so far"
                     + (f" ({fmt(st['unique'])} unique after the last dedup)" if st["unique"] else ""))
        if st["rate_gen"] > 0:
            lines.append(f"speed:      {st['rate_gen'] / 1e6:,.2f}M positions/min (last hour)")
            if "eta_gen_h" in st:
                lines.append(f"estimate:   generation done in ~{st['eta_gen_h']:.1f} h, then dedup and value "
                             f"rescoring ~{st['eta_rescore_h']:.0f} h (running time)")
                lines.append(f"generation: {when(st['gen_done_at'])}")
                lines.append(f"finished:   {when(st['finish_at'])}   (if it keeps running at this speed)")
        lines.append(f"rescored:   0 (starts after the generation)")
    lines.append(f"log:        {st['log']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- relabelling runs (run kind "relabel")
# RUN_DIR/.kind = "relabel": relabel_chunks.sh relabels existing chunks (root + every child move). Same status
# keys as a generation run where they mean the same, so the page's shared parts need no second code path.
def run_kind(d):
    try:
        return open(os.path.join(d, ".kind")).read().strip()
    except OSError:
        return ""


def relabel_index(d):
    """chunks.tsv: one row per finished file (name, positions, seconds, raw bytes, stored bytes, time)"""
    rows = []
    try:
        for ln in open(os.path.join(d, "chunks.tsv")):
            f = ln.rstrip("\n").split("\t")
            if len(f) >= 6:
                rows.append(dict(name=f[0], positions=int(f[1]), seconds=int(f[2]), bytes=int(f[3]),
                                 stored=int(f[4]), at=int(f[5])))
    except (OSError, ValueError):
        pass
    return rows


def relabel_done(d, cache=None, rows=None):
    """positions relabelled so far: finished files (index) + finished parts of the file in progress + an
    estimate for the part being written (movegen's partition files: records of 19 + 4 x moves bytes)"""
    rows = relabel_index(d) if rows is None else rows
    cache = {} if cache is None else cache
    names = {r["name"] for r in rows}
    pos = sum(r["positions"] for r in rows)
    per = sum(r["bytes"] - 12 for r in rows) / pos if pos else 49.3
    done, partial, final_tmp = pos, {}, {}
    try:
        with os.scandir(os.path.join(d, "out", "parts")) as it:
            for e in it:
                n = e.name
                m = re.match(r"(.+\.pol1\.tmp)\d+$", n)
                if m:
                    partial[m.group(1)] = partial.get(m.group(1), 0) + e.stat().st_size
                elif n.endswith(".pol1.tmp"):
                    final_tmp[n] = e.path
                else:
                    m = re.match(r"(.+)\.p\d+\.pol1$", n)
                    if m and m.group(1) not in names:
                        if e.path not in cache:
                            cache[e.path] = pol1_count(e.path)
                        done += cache[e.path]
    except OSError:
        pass
    done += sum(int(b / per) for b in partial.values())
    # a part whose partition files are gone but which is not renamed yet (a moment at its end)
    done += sum(pol1_count(p) for n, p in final_tmp.items() if n not in partial)
    return done


def collect_relabel(d, hist):
    now = time.time()

    def num(name):
        try:
            return int(open(os.path.join(d, name)).read().split()[0])
        except (OSError, ValueError, IndexError):
            return 0

    def text(name):
        try:
            return open(os.path.join(d, name)).read().strip()
        except OSError:
            return ""

    try:
        target, workers = (int(x) for x in open(os.path.join(d, ".args")).read().split())
    except (OSError, ValueError):
        target, workers = 0, 0
    total = num("total.positions") or target
    rows = relabel_index(d)
    done = relabel_done(d, rows=rows)
    hist.append((now, 0, done))
    hist[:] = [h for h in hist if now - h[0] <= 3600]
    run = alive(d)
    paused = os.path.exists(os.path.join(d, ".paused"))
    ready = text("relabel.ready").split(" ")[0] == str(target) and target > 0
    started = os.path.exists(os.path.join(d, "settings.used"))
    state = ("PAUSED" if paused else "running") if run else "FINISHED" if ready else \
        "not running" if started else "not started"

    def rate(span, least):
        h = [x for x in hist if now - x[0] <= span]
        if len(h) >= 2 and h[-1][0] - h[0][0] >= least:
            return (h[-1][2] - h[0][2]) / ((h[-1][0] - h[0][0]) / 60)
        return None

    rate_h, rate_3 = rate(3600, 1) or 0.0, rate(200, 100)
    chunk_rows = [r for r in rows if r["name"].startswith("data.c")]
    log = os.path.join(d, "pipeline.log")
    st = dict(updated=now, run_dir=d, active=d, kind="relabel", state=state, running=run, paused=run and paused,
              title="Relabelling of the 4B set", settings=text("settings.used"),
              current=text("current") if run else "", target=target,
              total=total, workers=workers, generated=0, unique=0, pieces_done=0, pieces_target=0, piece_size=0,
              rescoring=True, chunks=num("chunks.target"), chunks_done=len(chunk_rows),
              val_done=any(r["name"] == "val" for r in rows), rescored=done, base_n=done if state == "FINISHED" else 0,
              stored_bytes=sum(r["stored"] for r in rows), raw_bytes=sum(r["bytes"] for r in rows),
              rate_gen=0.0, rate_rescore=rate_h, rate_gen_3m=None, rate_rescore_3m=rate_3,
              hist_minutes=(hist[-1][0] - hist[0][0]) / 60 if len(hist) >= 2 else 0,
              throttle=throttle_info(d), log=log, log_tail=log_tail(log), pieces=[], segments=[],
              chunk_table=[dict(chunk=int(r["name"][6:]), positions=r["positions"], minutes=r["seconds"] / 60,
                                mb=r["stored"] / 1e6, at=r["at"]) for r in chunk_rows],
              phase="finished" if state == "FINISHED" else "relabel")
    st["problem"] = ""                     # why a run that should be running is not: the log's last ERROR line
    if not run and state != "FINISHED":
        try:
            with open(os.path.join(d, "pipeline.log"), "rb") as f:
                f.seek(max(0, os.path.getsize(f.name) - 4000))
                last = [l for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()][-1:]
            if last and "ERROR" in last[0]:
                st["problem"] = last[0].split("ERROR:", 1)[-1].strip()
        except OSError:
            pass
    if state != "FINISHED" and rate_h > 0 and total > done:
        st["eta_rescore_h"] = (total - done) / rate_h / 60
        st["finish_at"] = now + st["eta_rescore_h"] * 3600
    return st


def render_relabel(st):
    thr, total = st["throttle"], st["total"] or 1
    adapt = ""
    if "active" in thr and st["running"] and not st["paused"]:
        game = ", game detected (GPU 3D)" if "game" in thr.get("raw", "") else ""
        adapt = f" (adaptive: {thr['active']} of {thr['max']} engines active, other programs {thr.get('other', 0)} % CPU{game})"
    lines = [f"DarkHorse relabelling run      (updated {time.strftime('%F %T', time.localtime(st['updated']))})",
             f"state:      {st['state']}{adapt}",
             f"target:     {fmt(st['total'])} positions (root + every move, {st['workers']} workers)",
             f"settings:   {st['settings'] or 'not started yet'}"]
    if st["current"]:
        lines.append(f"now:        {st['current']}")
    if st.get("problem"):
        lines.append(f"stopped by: {st['problem']}")
    lines.append(f"relabelled: {fmt(st['rescored'])} of {fmt(total)} ({100 * st['rescored'] / total:.1f} %), "
                 f"{st['chunks_done']} of {st['chunks'] or '?'} chunks, validation set "
                 f"{'done' if st['val_done'] else 'not done'}")
    if st["rate_rescore"] > 0 and "finish_at" in st:
        lines.append(f"speed:      {st['rate_rescore'] / 1e3:,.0f}k positions/min (last hour)")
        lines.append(f"estimate:   done in ~{st['eta_rescore_h']:.1f} h of running time")
        lines.append(f"finished:   {when(st['finish_at'])}   (if it keeps running at this speed)")
    if st["stored_bytes"]:
        lines.append(f"files:      {st['stored_bytes'] / 1e9:.1f} GB in out/ ({st['raw_bytes'] / 1e9:.1f} GB unpacked)")
    lines.append(f"log:        {st['log']}")
    return "\n".join(lines) + "\n"


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--interval", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    d = a.run_dir
    known = {}
    # the speed history survives a restart of this writer (samples of the last hour)
    hist_file = os.path.join(d, ".status_hist.json")
    try:
        hist = [h for h in json.load(open(hist_file)) if time.time() - h[0] <= 3600]
    except (OSError, ValueError):
        hist = []
    while True:
        st = collect(d, hist)
        try:
            write_atomic(hist_file, json.dumps(hist))
        except OSError:
            pass
        st["jobs"] = collect_jobs(known)
        st["text"] = render_text(st)
        write_atomic(os.path.join(d, "STATUS.txt"), st["text"])
        write_atomic(os.path.join(d, "status.js"),
                     "window.DH_STATUS = " + json.dumps(st, indent=1) + ";\n")
        if a.once or not st["running"]:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- rescoring runs (cloud_rescore.sh)
# Runs listed in Training/rescore_runs.json (name, title, note, workdir, optional start_log of a script that
# waits before it starts the rescoring). Progress from WORKDIR/cloud_rescore.log + the files of the chunk in
# progress; speed over the last hour from samples kept in `hist` (name -> [(time, done)]).
RESCORE_LIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_runs.json")
_SPLIT_RE = re.compile(r"splitting .* \((\d+) positions\) into (\d+) random chunks")
_DONE_RE = re.compile(r"chunk (\d+)/(\d+): done, (\d+) positions")


def rescore_runs(hist):
    try:
        runs = json.load(open(RESCORE_LIST))
    except (OSError, ValueError):
        return []
    procs = None
    now = time.time()
    out = []
    for r in runs:
        w = r.get("workdir", "")
        s = dict(name=r.get("name"), title=r.get("title") or r.get("name"), note=r.get("note", ""), workdir=w,
                 log=os.path.join(w, "cloud_rescore.log"), total=0, chunks=0, chunks_done=0, done=0, state="waiting",
                 rate=None, eta_h=None, finish_at=None, log_tail=[])
        try:
            lines = open(s["log"], errors="replace").read().splitlines()
        except OSError:
            lines = []
        for ln in lines:
            m = _SPLIT_RE.search(ln)
            if m:
                s["total"], s["chunks"] = int(m.group(1)), int(m.group(2))
            m = _DONE_RE.search(ln)
            if m:
                s["chunks_done"] += 1
                s["done"] += int(m.group(3))
                s["chunks"] = s["chunks"] or int(m.group(2))
        s["done"] += sum(size(f, 19) for f in glob.glob(os.path.join(w, "*.tmp[0-9]*")))
        s["total"] = s["total"] or int(r.get("total") or 0)
        s["log_tail"] = [ln for ln in lines if ln[:2] == "20"][-6:]
        if r.get("start_log"):
            try:
                st_lines = open(r["start_log"]).read().splitlines()
                s["start_tail"] = st_lines[-3:]
            except OSError:
                st_lines = []
        else:
            st_lines = []
        if procs is None:
            procs = [(a, c) for _, a, c, _ in processes()]
        # the script itself (bash cloud_rescore.sh ... WORKDIR) or one of its movegen processes
        running = any(any(x.endswith("cloud_rescore.sh") for x in a[:3]) and w in a for a, _ in procs) or \
            any(a and os.path.basename(a[0]) == "movegen" and c.startswith(w) for a, c in procs)
        sdir = os.path.dirname(r.get("start_log") or "")
        waiting = bool(sdir) and any(any(x.endswith("start.sh") for x in a[:2]) and c == sdir for a, c in procs)
        if os.path.exists(os.path.join(w, "train.ready")):
            s["state"] = "finished"
            s["result"] = pol1_count(os.path.join(w, "train.children.samples"))
        elif running:
            s["state"] = "merging" if s["chunks"] and s["chunks_done"] >= s["chunks"] else "running"
        elif waiting:
            s["state"] = "waiting"
            s["waiting_for"] = (st_lines[-1] if st_lines else "")
        else:
            s["state"] = "stopped" if lines else "not started"
        h = hist.setdefault(s["name"], [])
        if not h or h[-1][1] != s["done"] or now - h[-1][0] > 300:
            h.append((now, s["done"]))
        h[:] = [x for x in h if now - x[0] <= 3600 * 2]
        win = [x for x in h if now - x[0] <= 3600] or h
        if s["state"] == "running" and len(win) >= 2 and win[-1][0] - win[0][0] >= 120 and win[-1][1] > win[0][1]:
            s["rate"] = (win[-1][1] - win[0][1]) / ((win[-1][0] - win[0][0]) / 60)   # positions per minute
            left = max(0, (s["total"] or 0) - s["done"])
            s["eta_h"] = left / s["rate"] / 60
            s["finish_at"] = now + s["eta_h"] * 3600
        out.append(s)
    return out
