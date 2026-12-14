#!/usr/bin/env python3
"""Local control page for DarkHorse jobs: status of the data run, SPRTs and SPSA runs
(same page as run_status.html) plus forms to queue SPRTs / SPSA runs, a job queue,
stop buttons and pause/resume of the data run.

    control_server.py [--port 8765] [--run-dir DIR] [--no-jobs]
    -> open http://localhost:8765 in the Windows browser

Start it detached:  setsid nohup python3 Training/scripts/control_server.py \
                        >> Training/control_server.log 2>&1 < /dev/null &

Safety:
- listens on 127.0.0.1 only; requests with another Host header are refused (DNS
  rebinding), POSTs need the X-DH header (a foreign web page cannot send it).
- no free shell commands: every action builds a fixed argument list from checked fields.
- stop only works for detected SPRT/SPSA processes (and queue jobs); it kills that
  process group (the match tool and its engines).

Queue: Training/job_queue.json, two lanes. SPRT/SPSA ("match" lane) start only when no
match tool (Train --match) and no spsa.py is running, so two of them never share the CPU,
also with jobs started outside the page. Training runs ("gpu" lane) start only when no
train_policy.py / train_value.py is running; the lanes are independent (a training runs
next to an SPRT, as before). The queue only advances while this server runs; jobs that are already
running are detached and survive a server restart.
"""
import argparse
import copy
import gzip
import glob
import shlex
import math
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_status as rs  # noqa: E402
import dh_catalog as cat
import engine_tab as et
import claude_jobs as cj  # noqa: E402

ROOT = os.environ.get("DH_ROOT", "/home/leaguerobin/DarkHorse")   # DH_ROOT: e.g. a rented GPU machine
TRAIN = os.path.join(ROOT, "Training")
REMOTE_CFG = os.path.join(TRAIN, "remote_access.json")   # phone access via tailscale serve (not in git)
_remote_lock = threading.Lock()
BUILD = os.path.join(ROOT, "cmake-build-debug")
ENGINES = os.path.join(TRAIN, "Engines")
POSITIONS = os.path.join(TRAIN, "Positions")
QUEUE = os.path.join(TRAIN, "job_queue.json")
ARCHIVE = os.path.join(TRAIN, "job_history.json")     # finished queue jobs, moved out of the queue after 24 h
WEBUI = os.path.join(TRAIN, "webui", "dist")
RUN_DIR_FOR_LOGS = "/mnt/c/TrainingData/vrun"     # set from --run-dir at startup         # the React page (npm run build in Training/webui)
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_status.html")
LOCAL_RUN = os.path.join(TRAIN, "scripts", "local_run.sh")
BINARIES = ["MainEngine-avx512", "MainEngine-vnni", "MainEngine"]
PYTHON = os.environ.get("DH_PYTHON", "/home/leaguerobin/training/bin/python")  # training venv
# training data: the Linux disk first (reading from /mnt/c is limited to ~80 MB/s, which
# capped small-net trainings at ~1.2M positions/s); the Windows copy stays selectable
DATA_DIRS = [os.path.join(ROOT, "TrainingData"), "/mnt/c/TrainingData", TRAIN]
EXP_LOGS = os.path.join(TRAIN, "exp_logs")
TOOL_LOGS = os.path.join(TRAIN, "tool_logs")
QUEUE_PAUSED = os.path.join(TRAIN, "job_queue.paused")
SUITES = os.path.join(TRAIN, "testsuite")
machine = None

NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")
OPT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}=[A-Za-z0-9_.+\-/]{1,300}$")
PARAM_RE = re.compile(r"^[A-Z0-9_]{1,40}$")

lock = threading.RLock()
known_jobs = {}


class Bad(Exception):
    pass


# ---------------- queue file ----------------
def load_queue():
    try:
        return json.load(open(QUEUE))
    except (OSError, ValueError):
        return []


def save_queue(q):
    tmp = QUEUE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(q, f, indent=1)
    os.replace(tmp, QUEUE)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except (OSError, TypeError, IndexError):
        return False


def busy():
    """a match tool or an SPSA run is using the CPU (also ones started outside the page)"""
    for pid, argv, cwd, out in rs.processes():
        name = os.path.basename(argv[0]) if argv else ""
        if name == "Train" and "--match" in argv:
            return f"match tool running (pid {pid})"
        if any(a.endswith("spsa.py") for a in argv[:3]):
            return f"SPSA running (pid {pid})"
    return None


def training_busy():
    for pid, argv, cwd, out in rs.processes():
        if any(os.path.basename(a) in rs.TRAIN_SCRIPTS for a in argv[:3]):
            return f"training running (pid {pid})"
    return None


def lane(j):
    return {"train": "gpu", "sprt": "match", "spsa": "match"}.get(j["kind"], "tools")


# ---------------- validation ----------------
def num(v, lo, hi, what, typ=int):
    try:
        x = typ(v)
    except (TypeError, ValueError):
        raise Bad(f"{what}: not a number")
    if not lo <= x <= hi:
        raise Bad(f"{what}: must be between {lo} and {hi}")
    return x


def opts(text, what):
    out = []
    for o in (text or "").replace(",", " ").split():
        o = o.lstrip("-")
        if not OPT_RE.match(o):
            raise Bad(f"{what}: '{o}' is not KEY=VALUE")
        out.append(o)
    return out


def book(v):
    b = os.path.basename(v or "")
    if not b.endswith(".book") or not os.path.isfile(os.path.join(POSITIONS, b)):
        raise Bad("book: unknown book")
    return b


def name_free(name, q, ignore=None):
    if not NAME_RE.match(name or ""):
        raise Bad("name: letters, digits and _ only (max 40)")
    for j in q:
        if j["name"] == name and j["state"] in ("queued", "running") and j["id"] != ignore:
            raise Bad(f"name: '{name}' is already queued or running")


def binary(v):
    # the three release builds, or an experiment build MainEngine-avx512-<suffix> (CMakeLists.txt:
    # bucket schemes -vbN/-pbN, widths -vlN, dual activation -dual) that exists in the build folder
    if v not in BINARIES and not re.fullmatch(r"MainEngine-avx512-[a-z0-9]+", v or ""):
        raise Bad("engine build: unknown")
    p = os.path.join(BUILD, v)
    if not os.path.isfile(p):
        raise Bad(f"engine build: {v} does not exist")
    return p


# ---------------- jobs ----------------
# Draw adjudication in SPRTs (Train --adj_draw_*): a draw once both engines reported |score| <= 10
# for their last 8 moves each, from ply 80. Default "shadow" until the rule is validated on enough
# games (it must never fire in a game that ends decisively); then switch ADJ_DEFAULT to "on".
ADJ_FLAGS = ["--adj_draw_count", "8", "--adj_draw_score", "10", "--adj_draw_min_ply", "80"]
ADJ_DEFAULT = "shadow"
# Tablebase adjudication in SPRTs and SPSA runs (Train --tb_path, Training/egdb_linux): a game
# ends at its first position in the 8-piece Kingsrow database with the exact result (the match
# condition of CheckerBoard with the 8-piece database). Verified 2026-12-01: 3.3M database
# positions of real games consistent, results of adjudicated games = database values.
TB_PATH = os.path.join(TRAIN, "TableBases", "kr_wld8")
TB_FLAGS = ["--tb_path", TB_PATH, "--tb_pieces", "8"]
TB_DEFAULT = "on"
# Tablebase SEARCH of both engines (MainEngine --tb_path; the CheckerBoard setup, standard since
# 2026-12-02): added to both engines' options at start unless already given. Jobs without the
# field (queued before 2026-12-05) keep their options as they are.
ENGINE_TB_OPTS = [f"tb_path={TB_PATH}", "tb_pieces=8", "tb_cache=32"]


def with_engine_tb(opts, on):
    """the options plus the engines' tablebase search (if on and not given already)"""
    opts = list(opts or [])
    if on and not any(o.startswith("tb_path=") for o in opts):
        opts += ENGINE_TB_OPTS
    return opts


def engine_tb_field(f):
    v = f.get("engine_tb") or "on"
    if v not in ("on", "off"):
        raise Bad("engine tablebase: on or off")
    if v == "on" and not os.path.isdir(TB_PATH):
        raise Bad(f"tablebase files missing in {TB_PATH} (engine tablebase: off to run without)")
    return v


def new_sprt(f, q):
    name = f.get("name", "").strip()
    name_free(name, q, f.get("replace"))
    mode = f.get("mode", "time")
    if mode not in ("time", "nodes"):
        raise Bad("mode: time or nodes")
    lo = num(f.get("elo0", 0), -20, 20, "elo0", float)
    hi = num(f.get("elo1", 2), -20, 20, "elo1", float)
    if hi <= lo:
        raise Bad("elo1 must be larger than elo0")
    from_spsa = spsa_state_path(f.get("from_spsa")) if f.get("from_spsa") else None
    if from_spsa:
        # the tuning run's own engine copy: same code the parameters were tuned for
        st = cat.read_json(from_spsa, {})
        eng = (st.get("args") or {}).get("engine")
        if not eng or not os.path.isfile(os.path.join(ENGINES, eng)):
            raise Bad("tuning run: its engine copy is missing")
        src = os.path.join(ENGINES, eng)
    else:
        src = binary(f.get("binary", "MainEngine-avx512"))
    j = dict(kind="sprt", name=name, mode=mode, elo0=lo, elo1=hi, book=book(f.get("book")),
             threads=num(f.get("threads", 14), 1, 64, "parallel games"),
             time=num(f.get("time", 20), 1, 10000, "time per move") if mode == "time" else 1000,
             nodes=num(f.get("nodes", 6000), 100, 10_000_000, "nodes") if mode == "nodes" else None,
             opts1=opts(f.get("opts1"), "engine 1 options"), opts2=opts(f.get("opts2"), "engine 2 options"),
             binary=os.path.basename(src))
    # draw adjudication of Train (ADJ_FLAGS): "shadow" only records where the rule would have ended
    # a game and how the game really ended (printed with the final result); "on" ends those games
    j["adj"] = f.get("adj") or ADJ_DEFAULT
    if j["adj"] not in ("off", "shadow", "on"):
        raise Bad("adj: off, shadow or on")
    j["engine_tb"] = engine_tb_field(f)
    j["tb"] = f.get("tb") or TB_DEFAULT
    if j["tb"] not in ("off", "shadow", "on"):
        raise Bad("tb: off, shadow or on")
    if j["tb"] != "off" and not os.path.isdir(TB_PATH):
        raise Bad(f"tablebase files missing in {TB_PATH} (tb: off to run without)")
    if mode == "nodes":
        j["opts1"] = [f"nodes={j['nodes']}"] + j["opts1"]
        j["opts2"] = [f"nodes={j['nodes']}"] + j["opts2"]
    suffix = f"n{j['nodes']}" if mode == "nodes" else f"{j['time']}ms"
    j["log"] = os.path.join(TRAIN, f"{name}_sprt_{suffix}.log")
    if os.path.exists(j["log"]):
        raise Bad(f"log {os.path.basename(j['log'])} exists already: choose another name")
    j["engine"] = f"{name}-dev"
    if from_spsa:
        # engine 1 = the tuned values, filled in when the tuning run has finished
        j.update(from_spsa=from_spsa, spsa_name=os.path.basename(from_spsa).replace("_state.json", ""),
                 spsa_engine=os.path.basename(src), binary=os.path.basename(src), resolved=False)
    # engine 1 from another build (binary1, e.g. a patched engine against the current one): snapshot now
    if f.get("binary1"):
        if from_spsa:
            raise Bad("engine 1 build: not with a tuning run")
        exe1 = binary(f["binary1"])
        j.update(engine1=f"{name}-dev1", engine1_build=os.path.basename(exe1))
        shutil.copy2(exe1, os.path.join(ENGINES, j["engine1"]))
    # engine 1 with a net of another bucket scheme needs its own build (MainEngine-avx512-vbN / -pbN);
    # engine 2 keeps the chosen build (the embedded nets)
    for o in j["opts1"]:
        k, _, v = o.partition("=")
        if k in ("value_file", "policy_file") and v.endswith(".quant"):
            exe = cat.eval_binary(v)
            if exe is None:
                raise Bad(f"engine 1: no engine build for the net {os.path.basename(v)} (its width L1)")
            if os.path.basename(exe) != "MainEngine-avx512":
                j.update(engine1=f"{name}-dev1", engine1_build=os.path.basename(exe))
                if os.path.exists(exe):
                    shutil.copy2(exe, os.path.join(ENGINES, j["engine1"]))
    # snapshot of the build at queue time
    shutil.copy2(src, os.path.join(ENGINES, j["engine"]))
    return j


def spsa_state_path(v):
    b = os.path.basename(v or "")
    p = os.path.join(TRAIN, b)
    if not re.match(r"^spsa[\w]*_state\.json$", b) or not os.path.isfile(p):
        raise Bad("tuning run: unknown state file")
    return p


def spsa_running(state_path, q):
    """is the tuning run with this state file running or still waiting in the queue?"""
    b = os.path.basename(state_path)
    for j in q:
        if j["kind"] == "spsa" and os.path.basename(j.get("state_file", "")) == b and j["state"] in ("queued", "running"):
            return True
    for pid, argv, cwd, out in rs.processes():
        if any(a.endswith("spsa.py") for a in argv[:3]) and os.path.basename(rs.opt(argv, "--state") or "") == b:
            return True
    return False


def resolve_from_spsa(j, q):
    """SPRT linked to a tuning run: wait while it runs; when it has completed all iterations,
    engine 1 gets the tuned values (rounded); if it ended early, the SPRT is cancelled.
    Returns True when the job can start."""
    if not j.get("from_spsa") or j.get("resolved"):
        return True
    if spsa_running(j["from_spsa"], q):
        return False
    st = cat.read_json(j["from_spsa"], None)
    if not st:
        return False
    k, n = st.get("k", 0), (st.get("args") or {}).get("iterations", 0)
    if not n or k < n:
        j.update(state="cancelled", ended=time.time(), result="tuning run ended early",
                 note=f"{j['spsa_name']} stopped at iteration {k} of {n}")
        return False
    # names and units of the tuning run's own engine copy (engine 1 of this SPRT): no conversion here
    tuned = [f"{p['name']}={int(math.floor(t + 0.5))}" for p, t in zip(st["params"], st["theta"])
             if p.get("tune") and p.get("c_end", 0) > 0]
    extra = (st.get("args") or {}).get("extra") or []  # fixed options of the run (e.g. a net) on both sides
    nodes = [o for o in j["opts1"] if o.startswith("nodes=")]
    user = [o for o in j["opts1"] if not o.startswith("nodes=")]
    j["opts1"] = nodes + extra + tuned + user
    j["opts2"] = j["opts2"] + [o for o in extra if o not in j["opts2"]]
    j.update(resolved=True, spsa_k=k, tuned_count=len(tuned))
    return True


def new_spsa(f, q):
    name = f.get("name", "").strip()
    name_free(name, q, f.get("replace"))
    src = binary(f.get("binary", "MainEngine-avx512"))
    only = [p.strip() for p in (f.get("only") or "").replace(",", " ").split()]
    for p in only:
        if not PARAM_RE.match(p):
            raise Bad(f"only: '{p}' is not a parameter name")
    start_from = f.get("start_from") or ""
    if start_from:
        start_from = os.path.basename(start_from)
        if not re.match(r"^spsa[\w]*_state\.json$", start_from) or not os.path.isfile(os.path.join(TRAIN, start_from)):
            raise Bad("start from: unknown state file")
    j = dict(kind="spsa", name=name, binary=os.path.basename(src),
             iterations=num(f.get("iterations", 3000), 10, 100000, "iterations"),
             time=num(f.get("time", 10), 1, 1000, "time per move"),
             threads=num(f.get("threads", 14), 1, 64, "parallel games"),
             book=book(f.get("book")), extra=opts(f.get("extra"), "fixed options"),
             only=only, start_from=start_from,
             r_end=num(f.get("r_end"), 0.0001, 0.5, "r_end", float) if f.get("r_end") not in (None, "") else None)
    j["engine_tb"] = engine_tb_field(f)
    j["tb"] = f.get("tb") or TB_DEFAULT
    if j["tb"] not in ("off", "on"):
        raise Bad("tb: off or on")
    if j["tb"] == "on" and not os.path.isdir(TB_PATH):
        raise Bad(f"tablebase files missing in {TB_PATH} (tb: off to run without)")
    j["state_file"] = os.path.join(TRAIN, f"spsa_{name}_state.json")
    j["log_file"] = os.path.join(TRAIN, f"spsa_{name}_log.csv")
    j["log"] = os.path.join(TRAIN, f"spsa_{name}.out")
    if os.path.exists(j["state_file"]):
        raise Bad(f"{os.path.basename(j['state_file'])} exists already: choose another name")
    j["engine"] = f"{name}-dev"
    shutil.copy2(src, os.path.join(ENGINES, j["engine"]))
    return j


_params_cache = {}


def engine_params(name="MainEngine-avx512"):
    """--list_params of a build: [{name, default, min, max, c_end, scale}] (c_end 0 = fixed switch)"""
    path = os.path.join(BUILD, name)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return []
    c = _params_cache.get(path)
    if c and c[0] == mt:
        return c[1]
    out = []
    try:
        r = subprocess.run([path, "--list_params"], capture_output=True, text=True, timeout=20)
        for line in r.stdout.splitlines():
            f = line.strip().split(",")
            if len(f) == 5:
                out.append(dict(name=f[0], default=int(f[1]), min=int(f[2]), max=int(f[3]), c_end=float(f[4]),
                                scale=f[0] in ("VALUE_SCALE_X100", "POLICY_SCALE_X100")))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    _params_cache[path] = (mt, out)
    return out


def prefer_local(path):
    """/mnt/c/TrainingData/X -> DarkHorse/TrainingData/X when that copy is complete (same
    size; copies are written as .part and renamed at the end): much faster to read"""
    if not path or not path.startswith("/mnt/c/TrainingData/"):
        return path
    loc = os.path.join(ROOT, "TrainingData", path[len("/mnt/c/TrainingData/"):])
    try:
        if os.path.getsize(loc) == os.path.getsize(path):
            return loc
    except OSError:
        pass
    return path


def data_files():
    out = []
    for d in DATA_DIRS:
        out += sorted(glob.glob(os.path.join(d, "*.samples")))
    return out


def data_file(v, what):
    v = os.path.realpath(v or "")
    if v not in [os.path.realpath(x) for x in data_files()]:
        raise Bad(f"{what}: unknown data file")
    return v


# extra options of a training job (training form, "extra options"): flag -> value type (None = no value)
TRAIN_EXTRA = {"--ft8": None, "--residual": None, "--res-buckets": int, "--res-depth": int, "--avg": None,
               "--swa-start": float, "--ema-half": int, "--batch-size": int, "--limit-val-batches": int,
               "--dual-act": None, "--optimizer": ("rangerlite", "radam", "adamw"), "--weight-decay": float,
               "--min-pieces": int, "--low-keep": float, "--lut-act": int}


def train_extra(text):
    """the whitelisted extra training options as an argv list (values checked)"""
    toks = shlex.split(text or "")
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t not in TRAIN_EXTRA:
            raise Bad(f"extra options: {t} is not allowed (allowed: {' '.join(TRAIN_EXTRA)})")
        out.append(t)
        typ = TRAIN_EXTRA[t]
        if isinstance(typ, tuple):   # a choice
            if i + 1 >= len(toks) or toks[i + 1] not in typ:
                raise Bad(f"extra options: {t} must be one of {', '.join(typ)}")
            out.append(toks[i + 1])
            i += 2
            continue
        if typ is not None:
            if i + 1 >= len(toks):
                raise Bad(f"extra options: {t} needs a value")
            try:
                v = typ(toks[i + 1])
            except ValueError:
                raise Bad(f"extra options: {t} {toks[i + 1]}: not a number")
            if v < 0 or (v == 0 and t != "--weight-decay"):
                raise Bad(f"extra options: {t} must be positive")
            out.append(str(v))
            i += 1
        i += 1
    return out


def new_train(f, q):
    name = (f.get("name") or "").strip()
    if f.get("resume"):
        r = next((x for x in resumable_runs() if x["name"] == name), None)
        if r:
            f = dict(f)
            for k in ("net", "l1", "epochs", "lr", "schedule", "warmup", "train", "label_mode", "temperature", "buckets"):
                if r.get(k) is not None:
                    f[k] = r[k]
            f["train_limit"] = r.get("train_limit") or 0
    if not name and not f.get("resume"):  # automatic name: net, L1 and the time of queueing
        name = f"{f.get('net', 'policy')}{f.get('l1') or ''}_{time.strftime('%m%d_%H%M')}"
    if not NAME_RE.match(name):
        raise Bad("run name: letters, digits and _ only (max 40)")
    for j in q:
        if j["kind"] == "train" and j["name"] == name and j["state"] in ("queued", "running") and j["id"] != f.get("replace"):
            raise Bad(f"run name: '{name}' is already queued or running")
    for pid, argv, cwd, out in rs.processes():
        if any(os.path.basename(a) in rs.TRAIN_SCRIPTS for a in argv[:3]) and rs.train_args(argv).get("run") == name:
            raise Bad(f"run name: '{name}' is training right now (pid {pid})")
    net = f.get("net")
    if net not in ("policy", "value"):
        raise Bad("net: policy or value")
    resume = bool(f.get("resume"))
    log = os.path.join(EXP_LOGS, name + ".log")
    if os.path.exists(log) and not resume:
        raise Bad(f"exp_logs/{name}.log exists: choose another run name or tick resume")
    if resume:
        _resumable_cache[0] = 0  # fresh state of the checkpoints
        rr = next((x for x in resumable_runs() if x["name"] == name), None)
        if rr and rr.get("epochs") and rr["epochs_done"] >= rr["epochs"] and not rr.get("mid_batch"):
            raise Bad(f"resume: '{name}' has finished all {rr['epochs']} epochs")
    if resume and not glob.glob(os.path.join(TRAIN, "Networks", name + "_*_ckpt", "last.ckpt")):
        raise Bad(f"resume: '{name}' has no checkpoint yet (it was stopped before the end of its first "
                  f"epoch, and runs from before 29/11 only saved checkpoints at epoch ends)")
    sched = f.get("schedule", "cosine")
    if sched not in ("cosine", "step"):
        raise Bad("schedule: cosine or step")
    j = dict(kind="train", name=name, net=net, resume=resume, log=log,
             train=data_file(prefer_local(f.get("train")), "training data"),
             val=data_file(prefer_local(f.get("val")), "validation data"),
             l1=num(f.get("l1", 1024 if net == "policy" else 2048), 32, 8192, "L1"),
             epochs=num(f.get("epochs", 8), 1, 1000, "epochs"),
             lr=num(f.get("lr", 5e-3), 1e-6, 1.0, "learning rate", float), schedule=sched,
             warmup=num(f.get("warmup", 0.01), 0, 0.5, "warm-up", float),
             train_limit=num(f.get("train_limit") or 0, 0, 10**12, "positions"),
             buckets=int(f.get("buckets") or 128), extra=train_extra(f.get("extra")))
    if j["buckets"] not in (1, 12, 32, 36, 128, 2561, 2562, 512):
        raise Bad("network architecture: unknown bucket scheme")
    ts = f.get("then_sprt")
    if ts:  # after the training: SPRT of the best epoch against the embedded net
        lo, hi = num(ts.get("elo0", 0), -20, 20, "elo0", float), num(ts.get("elo1", 2), -20, 20, "elo1", float)
        if hi <= lo:
            raise Bad("SPRT bounds: elo1 must be larger than elo0")
        j["then_sprt"] = dict(elo0=lo, elo1=hi, book=book(ts.get("book") or "mixed_40_100.book"),
                              mode="time" if net == "policy" else "nodes", time=20, nodes=6000)
    if net == "policy":
        lm = f.get("label_mode", "soft")
        if lm not in ("soft", "hard"):
            raise Bad("label mode: soft or hard")
        j["label_mode"] = lm
        j["temperature"] = num(f.get("temperature", 20), 0.1, 1000, "temperature", float)
    return j


def tool_log(kind, name):
    os.makedirs(TOOL_LOGS, exist_ok=True)
    return os.path.join(TOOL_LOGS, f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}_{name}.log")


def new_eval(f, q):
    path = os.path.realpath(f.get("path") or "")
    known = {x["path"] for r in cat.nets() for x in r["files"] if r["kind"] == "policy"}
    if path not in known:
        raise Bad("net: not a policy net of the catalogue")
    for j in q:
        if j["kind"] == "eval" and j["path"] == path and j["state"] in ("queued", "running"):
            raise Bad("this net is already queued for evaluation")
    val = data_file(f.get("val") or cat.DEFAULT_VAL, "validation data")
    name = re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(path)[:-6])[:40]
    exe = cat.eval_binary(path) or binary("MainEngine-avx512")   # residual policy nets: their build
    return dict(kind="eval", name=name, path=path, val=val, binary=os.path.basename(exe),
                scale=num(f.get("scale", 2.24), 0.1, 20, "policy scale", float), log=tool_log("eval", name))


def new_suite(f, q):
    label = (f.get("name") or "").strip() or "suite"
    if not NAME_RE.match(label):
        raise Bad("label: letters, digits and _ only (max 40)")
    suite = os.path.basename(f.get("suite") or "mid_tune.suite")
    if not suite.endswith(".suite") or not os.path.isfile(os.path.join(SUITES, suite)):
        raise Bad("suite: unknown")
    budgets = f.get("budgets") or "25000,75000,150000"
    if not re.match(r"^\d{3,8}(,\d{3,8}){0,5}$", budgets):
        raise Bad("budgets: comma-separated node counts")
    o = opts(f.get("options"), "engine options")
    if f.get("net"):
        net = os.path.realpath(f["net"])
        kind = cat.net_kind(net)
        if kind not in ("policy", "value") or not net.startswith(ROOT):
            raise Bad("net: not a loadable policy/value net")
        o = [f"{kind}_file={net}"] + o
        # a net with another bucket scheme needs its engine build (MainEngine-avx512-vbN / -pbN)
        exe = cat.eval_binary(net)
        if exe is None:
            raise Bad("net: no engine build for this net width (L1)")
        if os.path.basename(exe) != "MainEngine-avx512":
            return dict(kind="suite", name=label, suite=suite, budgets=budgets, options=o,
                        binary=os.path.basename(exe), log=tool_log("suite", label))
    src = binary(f.get("binary", "MainEngine-avx512"))
    return dict(kind="suite", name=label, suite=suite, budgets=budgets, options=o, binary=os.path.basename(src),
                log=tool_log("suite", label))


def new_merge(f, q):
    """merge a passed SPRT (from the history, by its log) into the engine and commit it"""
    log = f.get("log") or ""
    h = cat.history(set())
    x = next((x for x in h["sprt"] if x.get("log") == log), None)
    if not x:
        raise Bad("SPRT not found")
    if x.get("result") != "H1":
        raise Bad("only a passed SPRT (H1) can be merged")
    if log in cat.read_json(MERGED, {}):
        raise Bad(f"{x['name']} is already merged")
    for j in q:
        if j["kind"] == "merge" and j.get("sprt_log") == log and j["state"] in ("queued", "running"):
            raise Bad(f"{x['name']} is already queued for merging")
    t = str(x.get("time") or "")
    nodes = next((o.split("=", 1)[1] for o in x.get("opts1") or [] if o.startswith("nodes=")), None)
    spec = dict(kind="sprt", name=x["name"], log=log, result="H1", ended=x.get("ended"), opts1=x.get("opts1") or [], opts2=x.get("opts2") or [],
                book=x.get("book"), elo0=x.get("elo0"), elo1=x.get("elo1"), final=x.get("last") or {},
                mode="nodes" if nodes else "time", nodes=int(nodes) if nodes else None,
                time=(t.split() or ["?"])[0])
    os.makedirs(TOOL_LOGS, exist_ok=True)
    spec_path = os.path.join(TOOL_LOGS, f"merge_{int(time.time())}.json")
    json.dump(spec, open(spec_path, "w"))
    return dict(kind="merge", name=x["name"], spec=spec_path, sprt_log=log, log=tool_log("merge", x["name"]))


MERGED = os.path.join(TRAIN, "merged_sprts.json")


def review_pending(q):
    """a finished Claude removal waiting for the owner's commit / discard"""
    for j in q:
        if j["kind"] == "remove" and j["state"] == "done" and \
                cat.read_json(j.get("review") or "", {}).get("state") == "pending":
            return j
    return None


# jobs that change or rebuild the engine sources: they wait (queued) while a removal runs
# or its review is open, so a diff under review is never mixed with other changes
SOURCE_JOBS = ("remove", "merge", "build")


def source_job_blocked(j, q):
    if j["kind"] not in SOURCE_JOBS or j.get("after_review"):
        return None
    r = review_pending(q)
    if r:
        return f"waits for the review of {r['name']}"
    return None


def new_remove(f, q):
    """H0 SPRT of search switches: Claude removes them (no commit; the owner reviews)"""
    log = f.get("log") or ""
    x = next((x for x in cat.history(set())["sprt"] if x.get("log") == log), None)
    if not x or x.get("result") != "H0":
        raise Bad("only a rejected SPRT (H0) can be removed")
    plan = cj.remove_plan(x.get("opts1"), x.get("opts2"))
    if plan["state"] != "removable":
        raise Bad(plan["reason"])
    for j in q:  # the same SPRT only once (queued, running or waiting for its review)
        if j["kind"] == "remove" and j.get("sprt_log") == log and (
                j["state"] in ("queued", "running") or cat.read_json(j.get("review") or "", {}).get("state") == "pending"):
            raise Bad(f"the removal of {x['name']} is already queued or waits for its review")
    tid = f"r{int(time.time() * 1000)}"
    os.makedirs(TOOL_LOGS, exist_ok=True)
    spec = os.path.join(TOOL_LOGS, f"remove_{tid}.json")
    json.dump(dict(tid=tid, name=x["name"], log=log, opts1=x.get("opts1") or [], opts2=x.get("opts2") or [],
                   names=plan["names"], baseline=plan.get("baseline", [])), open(spec, "w"))
    return dict(kind="remove", name=x["name"], spec=spec, tid=tid, sprt_log=log,
                review=spec.replace(".json", ".review.json"), log=tool_log("remove", x["name"]))


def review_action(f, q, action):
    j = next((j for j in q if j["id"] == f.get("job") and j["kind"] == "remove"), None)
    rv = cat.read_json(j.get("review") or "", {}) if j else {}
    if not j or rv.get("state") != "pending":
        raise Bad("no pending review for this job")
    files = rv.get("files") or []
    if action == "discard":
        if files:
            subprocess.run(["git", "checkout", "--", *files], cwd=ROOT, check=True)
        rv["state"] = "discarded"
        cat.write_json(j["review"], rv)
        nb = new_build({}, q)
        nb.update(after_review=True, id=f"q{int(time.time() * 1000)}", state="queued", created=time.time(), git=cat.git_state())
        q.append(nb)
        return "discarded: the files are restored, a rebuild is queued"
    # only the files of this removal must be as reviewed (other commits in between are fine)
    diff = subprocess.run(["git", "diff", "--", *files], cwd=ROOT, capture_output=True, text=True).stdout
    since = subprocess.run(["git", "diff", "--stat", rv["head"], "HEAD", "--", *files], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    if diff[:400_000] != rv["diff"] or since:
        raise Bad("the files of this removal changed since the review was prepared: discard it or commit by hand")
    if not rv.get("bench_ok") and not f.get("force"):
        raise Bad("the bench check failed: discard it (or commit by hand after checking)")
    names = ", ".join(rv["names"])
    summary = "\n".join(l for l in (rv.get("summary") or "").splitlines() if l.strip().startswith(("-", "*", "•")))
    msg = f"Remove {names} (SPRT {rv['sprt']}: H0)\n\n" + (summary + "\n\n" if summary else "") + \
          f"Default behaviour unchanged: bench {rv['bench_ref']}."
    subprocess.run(["git", "add", "--", *files], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)
    h = subprocess.run(["git", "log", "--oneline", "-1"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rv.update(state="committed", commit=h.split()[0])
    cat.write_json(j["review"], rv)
    return f"committed {h}"


def new_build(f, q):
    for j in q:
        if j["kind"] == "build" and j["state"] in ("queued", "running"):
            raise Bad("a build is already queued")
    return dict(kind="build", name="build", log=tool_log("build", "all"))


BUILD_SCRIPT = """set -o pipefail
cd /home/leaguerobin/DarkHorse || exit 1
echo "== build"
cmake --build . --target MainEngine MainEngine-vnni MainEngine-avx512 -j 8 2>&1 | tail -20 || { echo BUILD FAILED; exit 1; }
echo "BUILD OK"
for b in MainEngine-avx512 MainEngine-vnni MainEngine; do
  echo "== bench $b"
  cmake-build-debug/$b --bench 2>&1 | grep "bench nodes"
done
"""


_resumable_cache = [0, []]


def ckpt_info(path):
    """hyper-parameters, epoch, step and learning-rate factor of a Lightning checkpoint, read
    from its zip without torch (tensors as plain floats, only scalars are needed)"""
    import pickle
    import struct
    import zipfile
    z = zipfile.ZipFile(path)
    pkl = next(x for x in z.namelist() if x.endswith("data.pkl"))
    base = pkl[:-len("data.pkl")]
    fmt = {"FloatStorage": "<f", "DoubleStorage": "<d", "LongStorage": "<q", "IntStorage": "<i"}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("torch") and name.endswith("Storage"):
                return name
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return lambda st, off, *a, **k: st(off) if callable(st) else None
            if mod.startswith(("torch", "numpy")):
                return lambda *a, **k: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            st, key = pid[1], pid[2]
            f = fmt.get(st if isinstance(st, str) else "", None)
            if not f:
                return None
            return lambda off: struct.unpack_from(f, z.read(f"{base}data/{key}"), off * struct.calcsize(f))[0]

    d = U(z.open(pkl)).load()
    r = dict(hp=d.get("hyper_parameters") or {}, epoch=d.get("epoch"), step=d.get("global_step"), batch=d.get("batch"))
    try:
        sc = d["lr_schedulers"][0]
        r["lr_factor"] = sc["_last_lr"][0] / sc["base_lrs"][0]
        r["sched_step"] = sc["last_epoch"]
    except Exception:
        pass
    return r


def infer_warmup(info, epochs, steps_per_epoch=None):
    """the cosine warm-up fraction that reproduces the checkpoint's learning rate (0.00..0.20)"""
    f, step, ep = info.get("lr_factor"), info.get("sched_step"), info.get("epoch")
    if f is None or not step or ep is None or not epochs:
        return None
    total = steps_per_epoch * epochs if steps_per_epoch else step / (ep + 1) * epochs
    lo = 0.93 ** 29
    best = None
    for i in range(0, 201):
        w = i / 1000
        warm = int(w * total)
        g = (step + 1) / warm if step < warm else lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1, (step - warm) / max(1, total - warm))))
        if best is None or abs(g - f) < best[0]:
            best = (abs(g - f), w)
    return best[1] if best[0] < 1e-3 else None


def resumable_runs():
    """training runs with a checkpoint, newest first, with the settings needed to continue them
    (from the checkpoint folder, the exported nets and the head of the training log)"""
    if time.time() - _resumable_cache[0] < 60:
        return _resumable_cache[1]
    out = []
    for d in glob.glob(os.path.join(TRAIN, "Networks", "*_ckpt")):
        full = os.path.basename(d)[:-5]                       # <run>_<size>M
        m = re.match(r"(.+)_([\d.]+)M$", full)
        if not m:
            continue
        name = m.group(1)
        ckpts = glob.glob(os.path.join(d, "epoch=*.ckpt"))
        lastp = os.path.join(d, "last.ckpt")
        if not os.path.exists(lastp) or name.endswith("fastdev") or "_fastdev" in full:
            continue
        done = 1 + max((int(re.search(r"epoch=(\d+)", c).group(1)) for c in ckpts), default=-1)
        mid = None
        try:
            li = ckpt_info(lastp)
            if li.get("batch"):  # paused inside an epoch
                mid = li["batch"]
                done = li["epoch"]
        except Exception:
            li = None
        ckpts = ckpts or [lastp]
        q = glob.glob(os.path.join(TRAIN, "Networks", full + "_*.quant"))
        net = cat.net_kind(q[0]) if q else "other"
        if net not in ("policy", "value"):
            continue
        r = dict(name=name, run_full=full, net=net, l1=1024 if net == "policy" else 2048, epochs_done=done, mid_batch=mid,
                 mtime=max(os.path.getmtime(c) for c in ckpts), train=None, positions=None, epochs=None,
                 lr=None, schedule=None)
        try:
            head = open(os.path.join(EXP_LOGS, name + ".log"), errors="ignore").read(20000).replace("\r", "\n")
            mm = re.search(r"run \S+: ([\d,]+) training positions from (\S+)", head)
            if mm:
                r["positions"], r["train"] = int(mm.group(1).replace(",", "")), mm.group(2)
            mm = re.search(r"lr schedule: (\w+), (\d+) epochs, peak lr ([\d.e+-]+)", head)
            if mm:
                r["schedule"], r["epochs"], r["lr"] = mm.group(1), int(mm.group(2)), float(mm.group(3))
        except OSError:
            pass
        try:  # settings stored in the last checkpoint
            info = li or ckpt_info(lastp)
            hp = info["hp"]
            if hp.get("l1"):
                r["l1"] = int(hp["l1"])
            r["buckets"] = int(hp.get("num_buckets") or 128)
            if net == "policy":
                r["label_mode"] = hp.get("label_mode", "hard")
                r["temperature"] = float(hp.get("temperature", 20))
            if r["schedule"] == "cosine":
                r["warmup"] = infer_warmup(info, r["epochs"], (r["positions"] // 8192) if r["positions"] else None)
            elif r["schedule"] == "step":
                r["warmup"] = 0.0
        except Exception:
            pass
        if r["train"] and r["positions"]:
            cnt = rs.pol1_count(r["train"])
            r["train_limit"] = r["positions"] if cnt and r["positions"] < cnt else 0
        out.append(r)
    out.sort(key=lambda r: -r["mtime"])
    _resumable_cache[:] = [time.time(), out]
    return out


def train_from_argv(argv):
    """fields of a detected training (started outside the queue) for 'resume'"""
    a = rs.train_args(argv)
    return dict(name=a.get("run", ""), net=a["net"], train=a.get("train"), val=a.get("val"),
                l1=a.get("l1"), epochs=a.get("max_epochs"), lr=a.get("lr", 5e-3), schedule=a.get("schedule", "cosine"),
                warmup=a.get("warmup", 0), label_mode=a.get("label_mode", "hard"),
                temperature=a.get("temperature", 20), train_limit=a.get("train_limit", 0), resume=True,
                buckets=int(a.get("buckets") or 128))


def command(j):
    if j["kind"] == "eval":
        return [os.path.join(BUILD, j["binary"]), "--policy_file", j["path"], "--policy_scale", f"{j['scale']:g}",
                "--policy_eval", j["val"]], ROOT
    if j["kind"] == "suite":
        cmd = (["python3", os.path.join(TRAIN, "scripts", "testsuite.py"), "run", os.path.join(SUITES, j["suite"])]
               + j["options"] + ["--engine", os.path.join(BUILD, j["binary"]), "--budgets", j["budgets"]])
        if not os.path.exists(os.path.join(BUILD, j["binary"])):   # bucket-scheme build: build it first
            return ["bash", "-c", f"echo '== building {j['binary']}' && cmake --build . --target {shlex.quote(j['binary'])} -j 8 "
                    f"2>&1 | tail -3 && " + " ".join(shlex.quote(c) for c in cmd)], ROOT
        return cmd, ROOT
    if j["kind"] == "build":
        return ["bash", "-c", BUILD_SCRIPT], ROOT
    if j["kind"] == "merge":
        return [sys.executable, os.path.join(TRAIN, "scripts", "merge_sprt.py"), j["spec"]], ROOT
    if j["kind"] == "remove":
        return [sys.executable, os.path.join(TRAIN, "scripts", "claude_jobs.py"), "remove", j["spec"]], ROOT
    if j["kind"] == "train":
        cmd = [PYTHON, "train_policy.py" if j["net"] == "policy" else "train_value.py",
               "--train", j["train"], "--val", j["val"], "--l1", str(j["l1"]), "--run", j["name"],
               "--max-epochs", str(j["epochs"]), "--lr", f"{j['lr']:g}", "--schedule", j["schedule"],
               "--warmup", f"{j['warmup']:g}"]
        if j["net"] == "policy":
            cmd += ["--label-mode", j["label_mode"], "--temperature", f"{j['temperature']:g}"]
        if j.get("train_limit"):
            cmd += ["--train-limit", str(j["train_limit"])]
        if j.get("buckets", 128) != 128:
            cmd += ["--buckets", str(j["buckets"])]
        cmd += j.get("extra") or []     # whitelisted (train_extra), e.g. --ft8 --residual --res-buckets 8 --avg
        if j["resume"]:
            cmd += ["--resume"]
        return cmd, TRAIN
    if j["kind"] == "sprt":
        cmd = ["./Train", "--match", "--engines", j.get("engine1") or j["engine"], j["engine"], "--time", str(j["time"]), str(j["time"]),
               "--threads", str(j["threads"]), "--book", "../Training/Positions/" + j["book"],
               "--sprt", f"{j['elo0']:g}", f"{j['elo1']:g}"]
        # every SPRT keeps its games (for mining test-suite positions, mine_suite.py)
        os.makedirs(os.path.join(TRAIN, "sprt_games"), exist_ok=True)
        cmd += ["--games_out", os.path.join(TRAIN, "sprt_games", j["name"] + ".games")]
        if j.get("adj", "off") != "off":
            cmd += ADJ_FLAGS + (["--adj_draw_shadow"] if j["adj"] == "shadow" else [])
        if j.get("tb", "off") != "off":
            cmd += TB_FLAGS + (["--tb_shadow"] if j["tb"] == "shadow" else [])
        etb = j.get("engine_tb") == "on"
        o1, o2 = with_engine_tb(j["opts1"], etb), with_engine_tb(j["opts2"], etb)
        if o1:
            cmd += ["--opts1"] + o1
        if o2:
            cmd += ["--opts2"] + o2
        if j.get("engine1") and not os.path.exists(os.path.join(ENGINES, j["engine1"])):
            # engine 1's bucket-scheme build did not exist at queue time: build and copy it first
            b, e1 = shlex.quote(j["engine1_build"]), shlex.quote(os.path.join(ENGINES, j["engine1"]))
            return ["bash", "-c", f"cd {shlex.quote(ROOT)} && cmake --build . --target {b} -j 8 2>&1 | tail -2 && "
                    f"cp cmake-build-debug/{b} {e1} && cd cmake-build-debug && " + " ".join(shlex.quote(c) for c in cmd)], BUILD
        return cmd, BUILD
    cmd = ["python3", "Training/spsa.py", "--engine", j["engine"], "--iterations", str(j["iterations"]),
           "--time", str(j["time"]), "--threads", str(j["threads"]), "--book", "../Training/Positions/" + j["book"],
           "--state", os.path.relpath(j["state_file"], ROOT), "--log", os.path.relpath(j["log_file"], ROOT)]
    cmd += ["--tb-path", TB_PATH if j.get("tb", "off") == "on" else "none"]
    extra = with_engine_tb(j["extra"], j.get("engine_tb") == "on")
    if extra:
        cmd += ["--extra"] + extra
    if j["only"]:
        cmd += ["--only", ",".join(j["only"])]
    if j["start_from"]:
        cmd += ["--start-from", os.path.join("Training", j["start_from"])]
    if j.get("r_end"):
        cmd += ["--r-end", f"{j['r_end']:g}"]
    return cmd, ROOT


def start(j):
    cmd, cwd = command(j)
    out = open(j["log"], "a")
    try:
        j["log_offset"] = os.path.getsize(j["log"])  # this job's part of a log shared with resumes
    except OSError:
        pass
    p = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)  # own process group: survives the server, stop kills the group
    out.close()
    j.update(state="running", pid=p.pid, started=time.time(), cmd=" ".join(cmd))
    threading.Thread(target=p.wait, daemon=True).start()  # reap it if it ends while we run


def train_result(j, q):
    """result of an ended training: paused / failed / stopped (with the epoch and progress) /
    finished. A run and its resumes share one log: this job's part starts at log_offset, for
    older jobs it is found by the order of the starts ("run NAME: ..." lines)"""
    try:
        text = open(j["log"], errors="ignore").read().replace("\r", "\n")
    except OSError:
        return "stopped"
    if "log_offset" in j:
        part = text[j["log_offset"]:]
    else:
        starts = [m.start() for m in re.finditer(r"^run \S+: [\d,]+ training positions", text, re.M)]
        same = sorted((x for x in q if x.get("kind") == "train" and x.get("log") == j["log"] and x.get("started")),
                      key=lambda x: x["started"])
        k = next((i for i, x in enumerate(same) if x["id"] == j["id"]), 0)
        if k < len(starts):
            end = starts[k + 1] if k + 1 < len(starts) else len(text)
            # a failed start may print no "run" line: then its part is what follows the previous one
            part = text[starts[k]:end]
        else:
            part = text[starts[-1]:] if starts else text
            if starts and len(starts) < len(same):
                part = text[starts[-1]:]
    mm = re.findall(r"paused: checkpoint after epoch (\d+) batch (\d+)/(\d+)", part)
    if mm:
        e, b, nb = map(int, mm[-1])
        return f"paused in epoch {e + 1} ({100 * b // nb} %), checkpoint saved"
    tail = part[-3000:]
    if "Traceback" in tail or "resume: no checkpoint" in tail:
        errs = re.findall(r"^(?:\w+\.)*\w*(?:Error|Exception|Exit)\b.*$", part, re.M)
        return "failed: " + (errs[-1] if errs else (tail.strip().splitlines() or ["?"])[-1])[:160]
    done = [int(x) for x in re.findall(r"^epoch (\d+) done:", part, re.M)]
    steps = re.findall(r"^epoch (\d+) step (\d+)/(\d+)", part, re.M)
    total = re.search(r"lr schedule: \w+, (\d+) epochs", part)
    total = int(total.group(1)) if total else None
    if total and done and max(done) + 1 >= total:
        return f"finished ({total} epochs)"
    if steps:
        e, b, nb = map(int, steps[-1])
        if not done or e > max(done):
            ck = f", last checkpoint after epoch {max(done) + 1}" if done else ", no checkpoint yet"
            return f"stopped in epoch {e + 1}{f' of {total}' if total else ''} (~{100 * b // nb} %){ck}"
    if done:
        return f"stopped after epoch {max(done) + 1}{f' of {total}' if total else ''}"
    return "stopped" if j.get("stopped") else "finished"


class LiveCount:
    """positions generated / rescored so far, counted once per second for the live display.
    Finished files never change: their counts are cached by name; only the files being
    written are stat'ed each second (~0.3 ms on /mnt/c), so this costs nothing measurable."""

    def __init__(self, run_dir):
        self.d = run_dir
        self.cache = {}            # finished file -> count
        self.piece_size, self.ps_time = 50_000_000, 0.0
        self.value = None

    def _piece_size(self):
        if time.time() - self.ps_time > 60:
            self.ps_time = time.time()
            try:
                m = re.search(r"pieces of (\d+) positions", open(os.path.join(self.d, "pipeline.log"), errors="ignore").read())
                if m:
                    self.piece_size = int(m.group(1))
            except OSError:
                pass
        return self.piece_size

    def count(self):
        if rs.run_kind(self.d) == "relabel":     # a relabelling run: finished files + parts + the part in progress
            self.value = dict(t=time.time(), generated=0, rescored=rs.relabel_done(self.d, self.cache))
            return self.value
        gen = 0
        try:
            with os.scandir(os.path.join(self.d, "gen.samples.pieces")) as it:
                for e in it:
                    n = e.name
                    if not n.startswith("piece"):
                        continue
                    if n.endswith(".samples.tmp"):
                        gen += e.stat().st_size // 18
                    elif n.endswith(".samples"):
                        if e.path not in self.cache:
                            self.cache[e.path] = e.stat().st_size // 18
                        gen += self.cache[e.path]
                    elif n.endswith(".used"):
                        gen += self._piece_size()
        except OSError:
            pass
        res = 0
        r = os.path.join(self.d, "rescore")
        try:
            with os.scandir(r) as it:
                for e in it:
                    n = e.name
                    if re.search(r"\.tmp\d+$", n):
                        res += e.stat().st_size // 19
                    elif (n.startswith("data.c") and n.endswith(".children.samples")) or n == "val.children.samples":
                        if e.path not in self.cache:
                            self.cache[e.path] = rs.pol1_count(e.path)
                        res += self.cache[e.path]
        except OSError:
            pass
        self.value = dict(t=time.time(), generated=gen, rescored=res)
        return self.value

    def loop(self):
        while True:
            try:
                self.count()
            except Exception as e:  # keep counting
                print(time.strftime("%F %T"), "live count error:", e, flush=True)
            time.sleep(1)


live = None


def policy_scale_default():
    try:
        return int(re.search(r"inline int POLICY_SCALE_X100 = (\d+)",
                             open(os.path.join(ROOT, "Checkers", "CheckerEngineX", "types.h")).read()).group(1))
    except (OSError, AttributeError):
        return 224


def chain_sprt(j, q):
    """training finished with a then_sprt: once every epoch is evaluated, queue the SPRT of the
    best epoch (policy: lowest regret, value: lowest loss) against the embedded net"""
    if not (j.get("result") or "").startswith("finished"):
        j.update(then_state="skipped", then_note="no SPRT: the training did not finish")
        return True
    if j.get("buckets", 128) != 128:
        j.update(then_state="skipped", then_note=f"no SPRT: SPRTs of {j['buckets']}-bucket nets need two different "
                                                 "engine builds (not supported yet); compare on the validation set")
        return True
    files = sorted(glob.glob(os.path.join(TRAIN, "Networks", glob.escape(j["name"]) + "_*M_[0-9]*.quant")),
                   key=lambda p: int(re.search(r"_(\d+)\.quant$", p).group(1)))
    if not files:
        j.update(then_state="skipped", then_note="no SPRT: no epoch files found")
        return True
    cache = cat.read_json(cat.EVAL_CACHE, {})
    metric = "regret" if j["net"] == "policy" else "loss"
    vals = {p: ((cache.get(p) or {}).get("metrics") or {}).get(metric) for p in files}
    if any(v is None for v in vals.values()):
        note = f"SPRT waits for the evaluation ({sum(v is not None for v in vals.values())}/{len(files)} epochs)"
        if j.get("then_note") != note:
            j.update(then_state="waiting", then_note=note)
            return True
        return False
    best = min(files, key=lambda p: vals[p])
    ep = int(re.search(r"_(\d+)\.quant$", best).group(1))
    ts = j["then_sprt"]
    opts1 = (f"policy_file={best} POLICY_SCALE_X100={policy_scale_default()}" if j["net"] == "policy"
             else f"value_file={best}")
    base = re.sub(r"[^A-Za-z0-9_]", "_", f"{j['name']}_e{ep}")[:36]
    name, k = base, 2
    while True:
        try:
            sj = new_sprt(dict(name=name, mode=ts["mode"], time=ts["time"], nodes=ts["nodes"], elo0=ts["elo0"],
                               elo1=ts["elo1"], book=ts["book"], opts1=opts1, opts2=""), q)
            break
        except Bad as e:
            if "exists" not in str(e) and "already" not in str(e) or k > 9:
                j.update(then_state="skipped", then_note=f"no SPRT: {e}")
                return True
            name, k = f"{base}_{k}", k + 1
    sj.update(id=f"q{int(time.time() * 1000)}", state="queued", created=time.time(), git=cat.git_state(),
              note=f"best epoch of {j['name']} ({metric} {vals[best]:.4g})")
    q.append(sj)
    j.update(then_state="queued", then_note=f"SPRT {name}: epoch {ep} ({metric} {vals[best]:.4g})")
    return True


def scheduler():
    while True:
        try:
            with lock:
                q = load_queue()
                changed = False
                for j in q:
                    if j["state"] == "running" and not pid_alive(j.get("pid")):
                        j.update(state="done", ended=time.time())
                        if j["kind"] == "train":
                            j["result"], j["result_v2"] = train_result(j, q), 2
                        if j["kind"] == "sprt":
                            r = rs.sprt_info(j["pid"], [], "", j["log"], j.get("started"))
                            j["result"] = r["result"] or "stopped"
                            j["final"] = r["last"]
                        elif j["kind"] == "remove":
                            try:
                                text = open(j["log"], errors="ignore").read()
                            except OSError:
                                text = ""
                            m = re.findall(r"^(REVIEW READY(?: \(WARNING\))?|FAILED):? ?(.*)$", text, re.M)
                            j["result"] = ("review ready" if m and m[-1][0] == "REVIEW READY" else
                                           "review ready, warning: " + m[-1][1][:120] if m and "WARNING" in m[-1][0]
                                           else "failed: " + (m[-1][1][:160] if m else "see the log"))
                        elif j["kind"] == "merge":
                            try:
                                text = open(j["log"], errors="ignore").read()
                            except OSError:
                                text = ""
                            m = re.findall(r"^(MERGED|NOT MERGED): (.*)$", text, re.M)
                            j["result"] = (f"merged {m[-1][1].split()[0]}" if m and m[-1][0] == "MERGED"
                                           else "not merged: " + m[-1][1][:160] if m else "failed")
                        elif j["kind"] in ("eval", "suite", "build"):
                            try:
                                text = open(j["log"], errors="ignore").read()
                            except OSError:
                                text = ""
                            if j["kind"] == "eval":
                                j["result"] = "ok" if cat.store_eval(j["path"], j["val"], text) else "failed"
                            elif j["kind"] == "suite":
                                cat.store_suite(j, text)
                                j["result"] = "; ".join(f"{r['budget'] // 1000}k {r['solved']}/{r['total']}"
                                                        for r in cat.parse_suite(text)) or "failed"
                            else:
                                cat.store_build(j, text)
                                b = cat.read_json(cat.BUILD_STATUS, {})
                                j["result"] = ("bench OK" if b.get("bench_ok") else
                                               "BUILD FAILED" if not b.get("build_ok") else "bench MISMATCH")
                        changed = True
                for j in list(q):  # trainings with a follow-up SPRT
                    if j["kind"] == "train" and j["state"] == "done" and j.get("then_sprt") and \
                            j.get("then_state") not in ("queued", "skipped") and j.get("result_v2") == 2:
                        changed = chain_sprt(j, q) or changed
                for j in q:
                    if j["kind"] == "train" and j["state"] == "done" and j.get("result_v2") != 2:
                        j["result"], j["result_v2"] = train_result(j, q), 2
                        changed = True
                shorter = archive_old(q)
                if len(shorter) != len(q):
                    q, changed = shorter, True
                paused = os.path.exists(QUEUE_PAUSED)
                for ln, is_busy in (("match", busy), ("gpu", training_busy), ("tools", lambda: None)):
                    if paused or any(j["state"] == "running" and lane(j) == ln for j in q) or is_busy():
                        continue
                    now = time.time()
                    nxt = None
                    for j in q:
                        if j["state"] == "queued" and lane(j) == ln and (j.get("not_before") or 0) <= now:
                            why = source_job_blocked(j, q)
                            if why:
                                if j.get("note") != why:
                                    j["note"], changed = why, True
                                continue
                            if j.get("note", "").startswith("waits for the review"):
                                j.pop("note")
                            if resolve_from_spsa(j, q):
                                nxt = j
                                break
                            changed = changed or j["state"] == "cancelled"
                    if nxt:
                        start(nxt)
                        changed = True
                if changed:
                    save_queue(q)
        except Exception as e:  # keep the scheduler alive
            print(time.strftime("%F %T"), "scheduler error:", e, flush=True)
        time.sleep(5)


def stop_pid(pid):
    """stop a detected SPRT/SPSA process (its whole process group)"""
    jobs = {j["pid"]: j for j in rs.collect_jobs({}) if j["running"]}
    q = load_queue()
    if pid not in jobs and not any(j.get("pid") == pid and j["state"] == "running" for j in q):
        raise Bad("not a running SPRT/SPSA/training job")
    try:
        pg = os.getpgid(pid)
    except OSError:
        raise Bad("process is gone")
    is_train = (jobs.get(pid, {}).get("kind") == "train" or
                any(j.get("pid") == pid and j["kind"] == "train" for j in q))
    if pg == pid:
        os.killpg(pg, signal.SIGTERM)
        # a training may be writing a checkpoint: give it up to 30 s before SIGKILL
        for _ in range(30 if is_train else 2):
            time.sleep(1)
            if not pid_alive(pid):
                break
        try:
            os.killpg(pg, signal.SIGKILL)
        except OSError:
            pass
    else:  # not a group leader: the process and its children
        kids = [p for p, argv, cwd, out in rs.processes() if ppid(p) == pid]
        for p in [pid] + kids:
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
    for j in q:
        if j.get("pid") == pid and j["state"] == "running":
            j["stopped"] = True
    save_queue(q)


def ppid(pid):
    try:
        return int(open(f"/proc/{pid}/stat").read().split(")")[-1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def data_run(action, run_dir):
    if action not in ("pause", "resume", "start"):
        raise Bad("unknown action")
    env = dict(os.environ, RUN_DIR=run_dir)
    r = subprocess.run(["bash", LOCAL_RUN, action], capture_output=True, text=True, timeout=120, env=env)
    out = (r.stdout + r.stderr).strip()
    # "start" is the owner's go: from then on the run also comes back by itself after a reboot
    if action == "start" and r.returncode == 0 and not os.environ.get("DH_NO_AUTOSTART"):
        r = subprocess.run(["bash", LOCAL_RUN, "autostart-install"], capture_output=True, text=True, timeout=120, env=env)
        out += "\n" + (r.stdout + r.stderr).strip()
        # the page's own autostart entry: without a run folder, so it shows the run of Training/data_run_dir
        penv = {k: v for k, v in os.environ.items() if k != "RUN_DIR"}
        r = subprocess.run(["bash", os.path.join(TRAIN, "scripts", "control.sh"), "autostart-install"],
                           capture_output=True, text=True, timeout=120, env=penv)
        out += "\n" + (r.stdout + r.stderr).strip()
    return out[-2000:]


# ---------------- status ----------------
rescore_hist = {}         # rescoring runs: name -> [(time, positions done)] for the speed
_st_cache = {}            # run_dir -> (time, status): shared by all open pages (each event stream asks every 3 s)
_st_lock = threading.Lock()


def status_data(run_dir):
    """the status, at most 1.5 s old (a POST clears it, so an action shows at once)"""
    with _st_lock:
        c = _st_cache.get(run_dir)
        if not c or time.time() - c[0] > 1.5:
            c = (time.time(), _status_data(run_dir))
            _st_cache[run_dir] = c
    return copy.deepcopy(c[1])   # callers add / remove keys


def _status_data(run_dir):
    """live status: data run, running jobs, queue and form data (sent to the page every few seconds)"""
    try:
        t = open(os.path.join(run_dir, "status.js")).read()
        st = json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))
    except (OSError, ValueError):
        st = dict(updated=time.time(), state="unknown", running=False, total=0, generated=0, pieces=[],
                  throttle={}, segments=[], text="status.js of the data run not found", log="", log_tail=[])
    # pause / resume show at once (the run's status file is rewritten only once a minute)
    if st.get("running") and st.get("state") in ("running", "PAUSED"):
        st["paused"] = os.path.exists(os.path.join(run_dir, ".paused"))
        st["state"] = "PAUSED" if st["paused"] else "running"
    st["rescore_runs"] = rs.rescore_runs(rescore_hist)   # cloud_rescore.sh runs (Training/rescore_runs.json)
    with lock:
        st["jobs"] = rs.collect_jobs(known_jobs)
        q = load_queue()
    st["server_time"] = time.time()
    try:
        st["engines_fixed"] = int(open(os.path.join(run_dir, ".throttle_fixed")).read().strip())
    except (OSError, ValueError):
        st["engines_fixed"] = None
    st["control"] = dict(
        queue=q, busy=busy(), gpu_busy=training_busy(),
        data_files=data_files(), data_counts={f: rs.pol1_count(f) for f in data_files()},
        train_runs=sorted({re.sub(r"_[\d.]+M_ckpt$", "", os.path.basename(p))
                           for p in glob.glob(os.path.join(TRAIN, "Networks", "*_ckpt"))}),
        books=sorted(os.path.basename(b) for b in glob.glob(os.path.join(POSITIONS, "*.book"))),
        binaries=[dict(name=b, mtime=os.path.getmtime(os.path.join(BUILD, b))) for b in BINARIES
                  if os.path.exists(os.path.join(BUILD, b))],
        spsa_states=sorted(os.path.basename(p) for p in glob.glob(os.path.join(TRAIN, "spsa*_state.json"))),
        spsa_params=engine_params(), resumable=resumable_runs(), explained=cj.explained_jobs(), purposed=cj.purposed_jobs(),
        param_notes=cj.param_notes()[0], param_notes_running=cj.param_notes()[1],
        can_resume={k: dict(epochs_done=v["epochs_done"], epochs=v.get("epochs"), mid_batch=v.get("mid_batch"))
                    for k, v in resumable_state(load_queue()).items()},
        bench_expected=cat.bench_expected(), paused=os.path.exists(QUEUE_PAUSED),
        suites=sorted(os.path.basename(x) for x in glob.glob(os.path.join(SUITES, "*.suite"))),
        build=cat.build_status(), git=cat.git_state())
    return st


def catalog_part(part, run_dir):
    if part == "history":
        jobs = rs.collect_jobs(known_jobs)
        running_logs = {j.get("log") for j in jobs if j["kind"] == "sprt" and j["running"]}
        h = cat.history(running_logs)
        live = {os.path.basename(j.get("state") or "") for j in jobs if j["kind"] == "spsa" and j["running"]}
        for x in h["spsa"]:
            x["running"] = os.path.basename(x["state"]) in live
        h["jobs"] = [j for j in read_archive() + load_queue() if j["state"] in ("done", "cancelled")]
        h["merged"] = cat.read_json(MERGED, {})
        # what a merge would change, for every passed SPRT (cheap: no build)
        import merge_sprt
        changed_at = merge_sprt.defaults_changed_at()
        q_all = load_queue() + read_archive()
        # recorded games of each SPRT (Train --games_out): counts from the engine-1 view
        for x in h["sprt"]:
            base = re.sub(r"_sprt(_[a-z0-9]+)?$", "", x["name"], flags=re.I)
            gf = os.path.join(TRAIN, "sprt_games", base + ".games")
            if os.path.exists(gf):
                res = [l.rstrip("\n").rsplit(";", 1)[-1] for l in open(gf, errors="ignore") if l.count(";") == 3]
                x["games"] = dict(path=gf, n=len(res), lost=res.count("0"), won=res.count("1"), draw=res.count("1/2"))
        for x in h["sprt"]:
            if x.get("result") == "H0":
                try:
                    x["remove_plan"] = cj.remove_plan(x.get("opts1"), x.get("opts2"))
                except Exception as e:
                    x["remove_plan"] = dict(state="none", reason=f"check failed: {e}")
                rj = [j for j in q_all if j["kind"] == "remove" and j.get("sprt_log") == x.get("log")]
                if rj:
                    last = max(rj, key=lambda j: j.get("created") or 0)
                    rv = cat.read_json(last.get("review") or "", {})
                    x["remove_job"] = dict(id=last["id"], state=last["state"], tid=last.get("tid"), note=last.get("note"),
                                           result=last.get("result"), review=rv.get("state"), commit=rv.get("commit"))
        for x in h["sprt"]:
            if x.get("result") == "H1" and x.get("log") not in h["merged"]:
                try:
                    x["merge_plan"] = merge_sprt.plan(x.get("opts1"), x.get("opts2"), x.get("ended"), changed_at)
                except Exception as e:
                    x["merge_plan"] = dict(state="manual", changes=[], reason=f"check failed: {e}")
        return h
    if part == "nets":
        return dict(nets=cat.nets(), suites=cat.suite_results(), auto_eval=dict(cat.auto_state), trash=cat.trash_list())
    if part == "machine":
        return machine.snapshot() if machine else {}
    raise Bad("unknown part")


def read_log(path):
    """last part of a job log (only .log/.out files of the training / tool directories)"""
    real = os.path.realpath(path or "")
    allowed = (TRAIN + os.sep, os.path.realpath(EXP_LOGS) + os.sep, os.path.realpath(TOOL_LOGS) + os.sep,
               os.path.realpath(RUN_DIR_FOR_LOGS) + os.sep)  # pipeline.log / throttle.log of the data run
    if not real.startswith(allowed) or not real.endswith((".log", ".out")) or not os.path.isfile(real):
        raise Bad("not a job log file")
    size = os.path.getsize(real)
    return dict(path=real, size=size, mtime=os.path.getmtime(real), lines=rs.clean_tail(real, 3000))


def read_archive():
    return cat.read_json(ARCHIVE, [])


def resumable_state(q):
    """name -> resumable run (checkpoint, epochs left or paused mid-epoch, nothing of the run
    queued or running): the one rule for every resume button and for keeping queue entries"""
    busy = {j["name"] for j in q if j["kind"] == "train" and j["state"] in ("queued", "running")}
    for pid, argv, cwd, out in rs.processes():   # trainings started outside the queue
        if any(os.path.basename(a) in rs.TRAIN_SCRIPTS for a in argv[:3]):
            busy.add(rs.train_args(argv).get("run"))
    out = {}
    for r in resumable_runs():
        if r["name"] in busy or r["name"] in out:
            continue
        if r.get("mid_batch") or (r.get("epochs") and r["epochs_done"] < r["epochs"]):
            out[r["name"]] = r
    return out


def keep_in_queue(j, q, res):
    """a finished entry stays while it is the newest entry of a resumable training"""
    if j["kind"] != "train" or j["name"] not in res:
        return False
    newest = max((x for x in q if x["kind"] == "train" and x["name"] == j["name"]), key=lambda x: x.get("created") or 0)
    return newest is j


def archive_old(q):
    """finished jobs older than 24 h leave the queue for the history; returns the shortened queue"""
    now = time.time()
    res = resumable_state(q)
    old = [j for j in q if j["state"] in ("done", "cancelled") and now - (j.get("ended") or j.get("created", now)) > 86400
           and not keep_in_queue(j, q, res)]
    if not old:
        return q
    cat.write_json(ARCHIVE, (read_archive() + old)[-2000:])
    return [j for j in q if j not in old]


_static_cache = {}        # (path, gzip) -> (mtime, bytes): the page's files, compressed once


def _static_body(full, zipped):
    mt = os.path.getmtime(full)
    c = _static_cache.get((full, zipped))
    if not c or c[0] != mt:
        b = open(full, "rb").read()
        c = (mt, gzip.compress(b, 9) if zipped else b)
        if len(_static_cache) > 200:
            _static_cache.clear()
        _static_cache[(full, zipped)] = c
    return c[1]


class Handler(BaseHTTPRequestHandler):
    server_version = "DarkHorseControl/1"

    def host_ok(self):
        """localhost, or a host name of Training/remote_access.json reached through `tailscale serve`
        (tailnet only): those requests carry the Tailscale login, which must be an allowed one;
        the first login seen is pinned (the tailnet has only the owner's devices)"""
        h = (self.headers.get("Host") or "").split(":")[0].lower()
        if h in ("localhost", "127.0.0.1"):
            return True
        cfg = cat.read_json(REMOTE_CFG, {})
        if h not in [x.lower() for x in cfg.get("hosts", [])]:
            return False
        login = (self.headers.get("Tailscale-User-Login") or "").strip().lower()
        if not login:   # not proxied by tailscale serve with an identity (e.g. funnel): refused
            return False
        logins = [x.lower() for x in cfg.get("logins", [])]
        if not logins:
            with _remote_lock:
                cfg = cat.read_json(REMOTE_CFG, {})
                if not cfg.get("logins"):
                    cfg["logins"] = [login]
                    cat.write_json(REMOTE_CFG, cfg)
                    print(time.strftime("%F %T"), f"remote access: login {login} pinned for {h}", flush=True)
                logins = [x.lower() for x in cfg["logins"]]
        return login in logins

    def gzip_ok(self):
        return "gzip" in (self.headers.get("Accept-Encoding") or "")

    def send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if len(b) > 8192 and self.gzip_ok():   # catalog / status: 40-250 KB of JSON
            b = gzip.compress(b, 4)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *args):
        if self.command == "POST":
            print(time.strftime("%F %T"), self.address_string(), fmt % args, flush=True)

    def do_GET(self):
        if not self.host_ok():
            return self.send(403, '{"error": "bad host"}')
        path = self.path.split("?")[0]
        if path in ("/api/claude/task", "/api/claude/review"):
            from urllib.parse import parse_qs, urlparse
            qs = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            if path == "/api/claude/task":
                return self.send(200, json.dumps(cj.task_view(qs.get("tid", ""))))
            jb = next((x for x in load_queue() + read_archive() if x["id"] == qs.get("job")), None)
            rv = cat.read_json(jb.get("review") or "", {}) if jb else {}
            return self.send(200, json.dumps(dict(rv, job=jb)))
        if path.startswith("/api/engine/"):  # Engine tab (engine_tab.py, not the queue)
            from urllib.parse import parse_qs, urlparse
            try:
                r = et.get(path, parse_qs(urlparse(self.path).query))
                return self.send(200, json.dumps(r)) if r is not None else self.send(404, '{"error": "not found"}')
            except et.Bad as e:
                return self.send(400, json.dumps({"ok": False, "error": str(e)}))
        try:
            if path == "/api/status":
                return self.send(200, json.dumps(status_data(self.server.run_dir)))
            if path == "/api/logfile":
                from urllib.parse import parse_qs, urlparse
                return self.send(200, json.dumps(read_log((parse_qs(urlparse(self.path).query).get("path") or [""])[0])))
            if path == "/api/trainmetrics":
                from urllib.parse import parse_qs, urlparse
                run = (parse_qs(urlparse(self.path).query).get("run") or [""])[0]
                return self.send(200, json.dumps(cat.train_metrics(run)))
            if path.startswith("/api/catalog/"):
                return self.send(200, json.dumps(catalog_part(path.rsplit("/", 1)[1], self.server.run_dir)))
            if path == "/api/events":
                return self.events()
        except Bad as e:
            return self.send(400, json.dumps({"ok": False, "error": str(e)}))
        if path in ("/classic", "/classic/"):
            return self.send(200, open(PAGE, "rb").read(), "text/html")
        if path == "/status.js":  # the classic page
            st = status_data(self.server.run_dir)
            running_logs = {j.get("log") for j in st["jobs"] if j["kind"] == "sprt" and j["running"]}
            st["catalog"] = dict(history=cat.history(running_logs), nets=cat.nets(), suites=cat.suite_results(),
                                 machine=machine.snapshot() if machine else {})
            return self.send(200, "window.DH_STATUS = " + json.dumps(st) + ";\n", "text/javascript")
        return self.static(path)

    def static(self, path):
        """files of the built React page; unknown paths get index.html (the page routes itself)"""
        rel = os.path.normpath(path.lstrip("/")) if path not in ("", "/") else "index.html"
        full = os.path.realpath(os.path.join(WEBUI, rel))
        if not full.startswith(os.path.realpath(WEBUI)) or not os.path.isfile(full):
            if rel.startswith("assets" + os.sep):
                # a missing build file (e.g. an old page after a rebuild asks for a renamed chunk):
                # 404, not index.html, so the browser reports a load error instead of HTML-as-JS
                return self.send(404, '{"error": "not found"}')
            full = os.path.join(WEBUI, "index.html")
        if not os.path.isfile(full):
            return self.send(200, open(PAGE, "rb").read(), "text/html")  # not built yet: classic page
        types = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
                 ".woff2": "font/woff2", ".woff": "font/woff", ".json": "application/json", ".png": "image/png",
                 ".webmanifest": "application/manifest+json"}
        ext = os.path.splitext(full)[1]
        zipped = ext in (".js", ".css", ".html", ".svg", ".json", ".webmanifest") and self.gzip_ok()
        body = _static_body(full, zipped)
        self.send_response(200)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Type", types.get(ext, "application/octet-stream") + ("; charset=utf-8" if ext in (".html", ".js", ".css") else ""))
        # hashed asset files never change; index.html must always be fresh
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if "/assets/" in full else "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def events(self):
        """server-sent events: the live status whenever it changes (checked every 3 s), heartbeat otherwise"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        last, last_send, tick, last_live = None, 0.0, 0, None
        try:
            while True:
                if tick % 3 == 0:  # the full status: checked every 3 s
                    st = status_data(self.server.run_dir)
                    st.pop("server_time", None)
                    body = json.dumps(st)
                    if body != last:
                        st["server_time"] = time.time()
                        self.wfile.write(b"event: status\ndata: " + json.dumps(st).encode() + b"\n\n")
                        self.wfile.flush()
                        last, last_send = body, time.time()
                # positions generated / rescored: every second (also a sign of life)
                lv = live.value if live else None
                if lv and lv is not last_live:
                    self.wfile.write(b"event: live\ndata: " + json.dumps(lv).encode() + b"\n\n")
                    self.wfile.flush()
                    last_live, last_send = lv, time.time()
                elif time.time() - last_send > 10:
                    # a real event (not a comment): the page counts it as a sign of life
                    self.wfile.write(b"event: ping\ndata: {}\n\n")
                    self.wfile.flush()
                    last_send = time.time()
                tick += 1
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_POST(self):
        if not self.host_ok() or self.headers.get("X-DH") != "1":
            return self.send(403, '{"error": "forbidden"}')
        try:
            return self._post()
        finally:
            with _st_lock:
                _st_cache.clear()

    def _post(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            f = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
            path = self.path.split("?")[0]
            msg = "ok"
            if path == "/api/claude/explain":  # read-only analysis of a finished job
                jb = next((x for x in read_archive() + load_queue() if x["id"] == f.get("id")), None)
                if not jb:
                    return self.send(400, json.dumps({"ok": False, "error": "job not found"}))
                tid, cached = cj.explain(jb, fresh=bool(f.get("fresh")))
                return self.send(200, json.dumps({"ok": True, "tid": tid, "cached": cached}))
            if path == "/api/claude/purpose":  # read-only: why is this job in the queue
                q = load_queue()
                jb = next((x for x in q + read_archive() if x["id"] == f.get("id")), None)
                if not jb:
                    return self.send(400, json.dumps({"ok": False, "error": "job not found"}))
                tid, cached = cj.purpose(jb, q, fresh=bool(f.get("fresh")))
                return self.send(200, json.dumps({"ok": True, "tid": tid, "cached": cached}))
            if path == "/api/claude/params":  # one sentence per tuning parameter (Sonnet, low effort)
                n = cj.explain_params(engine_params(), fresh=bool(f.get("fresh")))
                msg = ("Claude is explaining the parameters already" if n < 0 else
                       f"Claude explains {n} parameters (about a minute)" if n else "all parameters are explained already")
                return self.send(200, json.dumps({"ok": True, "asked": n, "message": msg}))
            if path == "/api/claude/stop":
                cj.stop(f.get("tid"))
                return self.send(200, json.dumps({"ok": True, "message": "stopped"}))
            if path.startswith("/api/engine/"):  # Engine tab: runs the engine directly
                try:
                    r = et.post(path, f)
                except et.Bad as e:
                    return self.send(400, json.dumps({"ok": False, "error": str(e)}))
                if r is None:
                    return self.send(404, '{"error": "not found"}')
                return self.send(200, json.dumps(dict(r, ok=True)))
            with lock:
                q = load_queue()
                if path in ("/api/queue/sprt", "/api/queue/spsa", "/api/queue/train", "/api/queue/resume",
                            "/api/queue/eval", "/api/queue/suite", "/api/queue/build", "/api/queue/merge",
                            "/api/queue/remove"):
                    if path.endswith("eval"):
                        j = new_eval(f, q)
                    elif path.endswith("suite"):
                        j = new_suite(f, q)
                    elif path.endswith("merge"):
                        j = new_merge(f, q)
                    elif path.endswith("remove"):
                        j = new_remove(f, q)
                    elif path.endswith("build"):
                        j = new_build(f, q)
                    elif path.endswith("sprt"):
                        j = new_sprt(f, q)
                    elif path.endswith("spsa"):
                        j = new_spsa(f, q)
                    elif path.endswith("train"):
                        j = new_train(f, q)
                    elif f.get("name"):  # resume a training by its run name (the checkpoint has the settings)
                        r = resumable_state(q).get(f["name"])
                        if not r:
                            raise Bad(f"'{f['name']}' cannot be resumed (finished, no checkpoint, or already "
                                      "queued / running)")
                        last = next((x for x in sorted(q + read_archive(), key=lambda x: -(x.get("created") or 0))
                                     if x["kind"] == "train" and x["name"] == f["name"]), {})
                        val = last.get("val") or os.path.join(ROOT, "TrainingData", "new.val.children.samples")
                        j = new_train(dict(name=f["name"], net=r["net"], resume=True, train=r.get("train"), val=val), q)
                    else:  # resume a training: from a queue entry or from a detected process
                        src = next((x for x in q if x["id"] == f.get("id")), None)
                        if src:
                            if src["kind"] != "train":
                                raise Bad("only trainings can be resumed")
                            fields = dict(src, resume=True)
                        else:
                            det = next((x for x in rs.collect_jobs({}) if x["kind"] == "train" and x["pid"] == f.get("pid")), None)
                            det = det or known_jobs.get(f"train-{f.get('pid')}")
                            if not det:
                                raise Bad("training not found")
                            fields = train_from_argv(["x"] + det["argv"])
                        j = new_train(fields, q)
                    j.update(id=f"q{int(time.time() * 1000)}", state="queued", created=time.time(), git=cat.git_state())
                    nb = f.get("not_before")
                    if nb:
                        j["not_before"] = num(nb, time.time() - 86400, time.time() + 30 * 86400, "start time", float)
                    rep = f.get("replace")
                    if rep:  # edit a waiting job: same place in the queue
                        k = next((i for i, x in enumerate(q) if x["id"] == rep and x["state"] == "queued"), None)
                        if k is None:
                            raise Bad("the job to edit is no longer waiting")
                        q[k] = j
                    elif f.get("queue_top"):  # in front of every waiting job
                        k = next((i for i, x in enumerate(q) if x["state"] == "queued"), len(q))
                        q.insert(k, j)
                    else:
                        q.append(j)
                    save_queue(q)
                    b = (training_busy() if lane(j) == "gpu" else busy() if lane(j) == "match"
                         else next((f"{x['kind']} running" for x in q if x["state"] == "running" and lane(x) == "tools"), None))
                    msg = f"{j['kind'].upper()} '{j['name']}' queued" + (f" (waits: {b})" if b else ", starts in a few seconds")
                elif path in ("/api/claude/review/commit", "/api/claude/review/discard"):
                    msg = review_action(f, q, path.rsplit("/", 1)[1])
                elif path == "/api/nets/trash":   # soft delete of a run (restorable)
                    key = os.path.basename(f.get("run") or "")
                    entry = next((r for r in cat.nets() if r["run"] == key), None)
                    if not entry:
                        raise Bad("run not found")
                    if entry.get("embedded"):
                        raise Bad("this run contains an embedded net")
                    name = cat.run_files(key)[0]
                    if any(j["kind"] == "train" and j["name"] == name and j["state"] in ("queued", "running") for j in q):
                        raise Bad(f"{name} is queued or training right now")
                    try:
                        msg = f"{key}: {cat.trash_run(key)} files moved to the trash"
                    except (ValueError, OSError) as e:
                        raise Bad(str(e))
                    _resumable_cache[0] = 0
                elif path == "/api/nets/restore":
                    try:
                        msg = f"{cat.restore_run(f.get('id') or '')} restored"
                    except (ValueError, OSError) as e:
                        raise Bad(str(e))
                    _resumable_cache[0] = 0
                elif path == "/api/queue/cancel":
                    for j in q:
                        if j["id"] == f.get("id") and j["state"] == "queued":
                            j["state"] = "cancelled"
                    save_queue(q)
                elif path == "/api/queue/move":
                    ids = [j["id"] for j in q if j["state"] == "queued"]
                    i = ids.index(f.get("id")) if f.get("id") in ids else -1
                    d = -1 if f.get("dir") == "up" else 1
                    if i >= 0 and 0 <= i + d < len(ids):
                        a = next(k for k, j in enumerate(q) if j["id"] == ids[i])
                        b2 = next(k for k, j in enumerate(q) if j["id"] == ids[i + d])
                        q[a], q[b2] = q[b2], q[a]
                        save_queue(q)
                elif path == "/api/queue/clear":
                    # finished, failed and cancelled jobs; trainings that can be resumed stay
                    res = resumable_state(q)
                    kept = [j for j in q if j["state"] in ("queued", "running") or keep_in_queue(j, q, res)]
                    n_res = sum(1 for j in kept if j["state"] not in ("queued", "running"))
                    msg = f"removed {len(q) - len(kept)} finished jobs" + (
                        f"; {n_res} resumable training{'s' if n_res != 1 else ''} kept" if n_res else "")
                    q = kept
                    save_queue(q)
                elif path == "/api/queue/pause":
                    if f.get("paused"):
                        open(QUEUE_PAUSED, "w").close()
                        msg = "queue paused: running jobs continue, no new job starts"
                    else:
                        if os.path.exists(QUEUE_PAUSED):
                            os.remove(QUEUE_PAUSED)
                        msg = "queue resumed"
                elif path == "/api/bench_expected":
                    v = num(f.get("value"), 1, 10**12, "bench signature")
                    with open(cat.BENCH_EXPECTED, "w") as fh:
                        fh.write(f"{v}\n")
                    msg = f"expected bench signature set to {v}"
                elif path == "/api/stop":
                    stop_pid(int(f.get("pid")))
                    msg = "stopped"
                elif path == "/api/datarun/engines":
                    fx = os.path.join(self.server.run_dir, ".throttle_fixed")
                    if f.get("count") in (None, "", "auto"):
                        if os.path.exists(fx):
                            os.remove(fx)
                        msg = "engines: automatic (the throttle decides again)"
                    else:
                        c = num(f.get("count"), 0, 64, "engines")
                        with open(fx, "w") as fh:
                            fh.write(f"{c}\n")
                        msg = f"engines fixed at {c} (applied within ~15 s; an SPRT / tuning run still freezes them)"
                elif path == "/api/datarun":
                    msg = data_run(f.get("action"), self.server.run_dir)
                else:
                    return self.send(404, '{"error": "not found"}')
            self.send(200, json.dumps({"ok": True, "message": msg}))
        except Bad as e:
            self.send(400, json.dumps({"ok": False, "error": str(e)}))
        except Exception as e:
            self.send(500, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--run-dir", default=None,
                    help="the data run to show (default: the folder named in Training/data_run_dir, "
                         "else /mnt/c/TrainingData/vrun)")
    ap.add_argument("--no-jobs", action="store_true",
                    help="tests: a second server next to the real one; it starts no queued jobs and no net evaluations")
    a = ap.parse_args()
    if not a.run_dir:
        try:
            a.run_dir = open(os.path.join(TRAIN, "data_run_dir")).read().split("\n")[0].strip() or None
        except OSError:
            pass
        a.run_dir = a.run_dir or "/mnt/c/TrainingData/vrun"
    ThreadingHTTPServer.daemon_threads = True  # open event streams must not block a restart
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.run_dir = a.run_dir
    global RUN_DIR_FOR_LOGS
    RUN_DIR_FOR_LOGS = a.run_dir
    global machine
    machine = cat.Machine(a.run_dir)
    if not a.no_jobs:
        threading.Thread(target=scheduler, daemon=True).start()
    global live
    live = LiveCount(a.run_dir)
    threading.Thread(target=live.loop, daemon=True).start()
    if not a.no_jobs:
        threading.Thread(target=cat.auto_eval_loop, daemon=True).start()  # evaluates every net on the common validation set
    print(time.strftime("%F %T"), f"control page on http://localhost:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
