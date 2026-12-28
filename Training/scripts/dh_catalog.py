"""Data for the control page beyond the live status (used by control_server.py):
SPRT/SPSA history, the net catalogue with cached offline evaluations, test-suite results,
the last build + bench, git state and a machine monitor (CPU per job, GPU, RAM, disk).
"""
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time

import run_status as rs

ROOT = os.environ.get("DH_ROOT", "/home/leaguerobin/DarkHorse")   # DH_ROOT: e.g. a rented GPU machine
TRAIN = os.path.join(ROOT, "Training")
NETS = os.path.join(TRAIN, "Networks")
EVAL_CACHE = os.path.join(TRAIN, "net_eval_cache.json")
SUITE_RESULTS = os.path.join(TRAIN, "testsuite_results.json")
BUILD_STATUS = os.path.join(TRAIN, "build_status.json")
BENCH_EXPECTED = os.path.join(TRAIN, "bench_expected.txt")
DEFAULT_VAL = "/mnt/c/TrainingData/new.val.children.samples"
EMBEDDED = {"policy": "policy_ft8_1B40_998.5M-ema_39.quant", "value": "value2048_res8_rel40.quant"}
# loadable sizes of .quant files: Network<1024,32,32,128,128> policy, Network<2048,32,32,1,128> value
SIZES = {5443584: "policy", 9548288: "value"}
BUCKET_COUNTS = (128, 1, 12, 32, 36, 256, 512)   # bucket counts of the Position::bucket_index schemes
ENGINE_L1 = {"value": 2048, "policy": 1024}   # the engine's net widths (Network<...> in GameLogic)
_arch_cache = {}


def quant_arch(path):
    """(kind, L1, buckets) of a .quant from its size (no header in the format): accumulator
    120*2L1 int16 + 2L1 bias, then per bucket L1*32 int8 + 32 int32 + 32*32 + 32 int32 +
    32*Out int8 + Out int32 (value Out 1, policy Out 128); None if nothing fits"""
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size in _arch_cache:
        return _arch_cache[size]
    # value nets with the newer hidden stacks (dual activation, residual 128 / 8 buckets): their
    # first two layers are the classic 2048 / 128-bucket ones (eval_binary picks their build)
    lay = res_layout_full(path)
    if is_dual_value(path) or lay:
        _arch_cache[size] = ("policy", 1024, 128) if lay and lay[0] == "policy" else ("value", 2048, lay[3] if lay else 128)
        return _arch_cache[size]
    res = None
    for kind, out in (("value", 1), ("policy", 128)):
        for l1 in sorted({32 * k for k in range(1, 257)}, key=lambda x: abs(x - ENGINE_L1[kind])):
            base, per = 120 * 2 * l1 * 2 + 2 * l1 * 2, l1 * 32 + 128 + 1024 + 128 + 32 * out + 4 * out
            for nb in BUCKET_COUNTS:
                if base + nb * per == size:
                    res = (kind, l1, nb)
                    break
            if res:
                break
        if res:
            break
    _arch_cache[size] = res
    return res


def net_scheme(path):
    """bucket scheme ID of a net (Position::bucket_index): from <run>.scheme next to the nets
    (written by the training), else from the file size (the count is the ID, except for the
    two 256-bucket schemes F 2561 / G 2562: None without the file)"""
    a = quant_arch(path)
    if not a:
        return None
    # NET_<epoch>.quant, and the averaged weights NET-ema_<epoch> / NET-swa_<epoch> of the same run
    run = re.sub(r"(-ema|-swa)?_\d+\.quant$", "", os.path.basename(path))
    try:
        txt = open(os.path.join(os.path.dirname(path) or NETS, run + ".scheme")).read().strip()
    except OSError:
        txt = ""
    try:
        sc = int(txt)
        if (256 if sc in (2561, 2562) else sc) == a[2]:
            return sc
    except ValueError:
        pass
    return None if a[2] == 256 else a[2]


def is_dual_value(path):
    """value net 2048 wide, 128 buckets, with the dual activation (train_value.py --dual-act: the
    second hidden layer has 2*32 inputs); the file size identifies it"""
    l1, nb = 2048, 128
    size = 120 * 2 * l1 * 2 + 2 * l1 * 2 + nb * (l1 * 32 + 128 + 64 * 32 + 128 + 32 + 4)
    try:
        return os.path.getsize(path) == size
    except OSError:
        return False


def res_layout_full(path):
    """net with the residual stack (train_value.py / train_policy.py --residual: first hidden layer
    32, D - 1 residual layers 64 -> 32, output over D * 64, activation biases): (kind, buckets of the
    residual part (128 or 8), depth D, buckets of the first hidden layer (128, or 256 for F/G)) or
    None; the file size identifies it"""
    w = 32
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    for kind, l1, out in (("value", 2048, 1), ("policy", 1024, 128)):
        for nb in (128, 256):
            for rb in (128, 8):
                for d in (4, 6, 8):
                    if size == (120 * 2 * l1 * 2 + 2 * l1 * 2 + nb * (l1 * w + w * 4) + (d - 1) * rb * (2 * w * w + w * 4)
                                + rb * (d * 2 * w * out + out * 4) + rb * d * 2 * w * 4):
                        return kind, rb, d, nb
    return None


def res_layout_of(path):
    """(kind, buckets of the residual part, depth D) of a residual net, or None (see res_layout_full)"""
    lay = res_layout_full(path)
    return lay[:3] if lay else None


def res_buckets_of(path):
    lay = res_layout_of(path)
    return lay[1] if lay else None


def is_res_value(path):
    return res_buckets_of(path) is not None


def eval_binary(path):
    """engine build that can load this net (None: no engine build for this L1 / scheme)"""
    if is_dual_value(path):
        return os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512-dual")
    lay = res_layout_of(path)
    if lay:
        kind, rb, d = lay
        if kind == "policy":   # build with the residual policy net (8 buckets, depth 4 only)
            return os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512-pres8") if (rb, d) == (8, 4) else None
        sc = net_scheme(path)
        if sc is None:   # a 256-bucket net without its .scheme file (F or G): no build can be chosen
            return None
        if sc != 128 and (rb, d) == (8, 4):   # CMake names these MainEngine-avx512-vb<scheme>-res8
            return os.path.join(ROOT, "cmake-build-debug", f"MainEngine-avx512-vb{sc}-res8")
        return os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512-res" + ("8" if rb == 8 else "")
                            + (f"-d{d}" if d != 4 else "") + (f"-vb{sc}" if sc not in (None, 128) else ""))
    a = quant_arch(path)
    if not a or a[1] != ENGINE_L1[a[0]]:
        return None
    sc = net_scheme(path)
    if sc is None:
        return None
    if sc == 128:
        # plain value nets (before 2026-12-06): the default builds have the residual stack since then
        return os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512-plain") if a[0] == "value" else ENGINE_BIN
    return os.path.join(ROOT, "cmake-build-debug", f"MainEngine-avx512-{'vb' if a[0] == 'value' else 'pb'}{sc}")


def read_json(path, default):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


# ---------------- git ----------------
def git_state():
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no", "--",
                                "Checkers"], capture_output=True, text=True, timeout=10).stdout.rstrip()
        return dict(commit=head, dirty=bool(dirty), changed=[l[3:] for l in dirty.splitlines()][:20])
    except (OSError, subprocess.SubprocessError):
        return dict(commit="?", dirty=False, changed=[])


# ---------------- SPRT history ----------------
_hist_cache = {}


def sprt_log(path):
    st = os.stat(path)
    key = (st.st_mtime, st.st_size)
    c = _hist_cache.get(path)
    if c and c[0] == key:
        return c[1]
    r = dict(name=os.path.basename(path)[:-4], log=path, ended=st.st_mtime, opts1=[], opts2=[], book="",
             time="", elo0=None, elo1=None, last=None, result=None)
    try:
        with open(path, errors="ignore") as f:
            for line in f:
                if line.startswith("Engine 1 options:") or line.startswith("Engine 2 options:"):
                    toks = line.split(":", 1)[1].split()
                    opts = [f"{toks[i].lstrip('-')}={toks[i + 1]}" for i in range(0, len(toks) - 1, 2)]
                    r["opts1" if line.startswith("Engine 1") else "opts2"] = opts
                elif line.startswith("OpeningBook:"):
                    r["book"] = os.path.basename(line.split(":", 1)[1].strip())
                elif line.startswith("Time:"):
                    r["time"] = line.split(":", 1)[1].strip()
                elif line.startswith("SPRT:"):
                    m = re.search(r"elo0 ([-\d.]+) elo1 ([-\d.]+)", line)
                    if m:
                        r["elo0"], r["elo1"] = float(m.group(1)), float(m.group(2))
                elif "games" in line:
                    m = rs.GAMES_RE.search(line)
                    if m:
                        g = m.groups()
                        r["last"] = dict(games=int(g[0]), elo=float(g[5]), err=float(g[6]), llr=float(g[7]),
                                         lo=float(g[8]), hi=float(g[9]))
                        if line.startswith("Final"):
                            r["result"] = "H1" if float(g[7]) >= float(g[9]) else "H0" if float(g[7]) <= float(g[8]) else "stopped"
    except OSError:
        pass
    _hist_cache[path] = (key, r)
    return r


def history(running_logs):
    rows = []
    for p in glob.glob(os.path.join(TRAIN, "*sprt*.log")):
        r = dict(sprt_log(p))
        if r["last"] is None:
            continue
        if not r["result"]:
            r["result"] = "running" if p in running_logs else "stopped"
        rows.append(r)
    rows.sort(key=lambda r: -r["ended"])
    spsa = []
    for p in glob.glob(os.path.join(TRAIN, "spsa*_state.json")):
        d = read_json(p, None)
        if not d:
            continue
        a = d.get("args", {})
        spsa.append(dict(name=os.path.basename(p).replace("_state.json", ""), state=p, k=d.get("k", 0),
                         iterations=a.get("iterations"), time=a.get("time"), book=os.path.basename(a.get("book") or ""),
                         engine=a.get("engine"), ended=os.path.getmtime(p),
                         tuned=sum(1 for x in d.get("params", []) if x.get("tune") and x.get("c_end", 0) > 0)))
    spsa.sort(key=lambda r: -r["ended"])
    return dict(sprt=rows, spsa=spsa)


# ---------------- nets ----------------
def net_kind(path):
    a = quant_arch(path)
    return a[0] if a else "other"


TB_CACHE = os.path.join(TRAIN, "tb_cache2.json")  # per epoch: loss, mae, sign_acc, value_acc, value_regret, bias
LIGHTNING = os.path.join(TRAIN, "lightning_logs")
VENV_PY = os.environ.get("DH_PYTHON", "/home/leaguerobin/training/bin/python")
_hash_cache = {}
VALUE_KEYS = ("val_loss", "mae_cp", "sign_acc", "value_acc", "value_regret", "bias")


def file_hash(p):
    import hashlib
    st = os.stat(p)
    key = (st.st_mtime, st.st_size)
    c = _hash_cache.get(p)
    if c and c[0] == key:
        return c[1]
    h = hashlib.sha1(open(p, "rb").read()).hexdigest()
    _hash_cache[p] = (key, h)
    return h


_vl_lock = threading.Lock()
_vl_busy = False
_vl_last = {}             # run -> time of its last re-read (throttles runs that are still training)


def _vl_refresh(stale):
    global _vl_busy
    try:
        res = subprocess.run([VENV_PY, os.path.join(TRAIN, "scripts", "tb_scalars.py")] +
                             [os.path.join(LIGHTNING, r) for r, _ in stale],
                             capture_output=True, text=True, timeout=300)
        data = json.loads(res.stdout or "{}")
        with _vl_lock:
            cache = read_json(TB_CACHE, {})
            for r, key in stale:
                cache[r] = dict(key=key, epochs=data.get(r, []))
            write_json(TB_CACHE, cache)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        print(time.strftime("%F %T"), "tb_scalars failed:", e, flush=True)
    finally:
        _vl_busy = False


def val_losses(runs):
    """{run_full: [[epoch, val_loss, mae_cp], ...]} from TensorBoard. Never blocks: changed runs are
    re-read in the background (one TensorBoard process for all of them) and show up on the next
    request; a run that is still training (log written in the last 10 min) at most every 3 min"""
    global _vl_busy
    cache = read_json(TB_CACHE, {})
    stale, now = [], time.time()
    for r in runs:
        ev = glob.glob(os.path.join(LIGHTNING, r, "**", "events.*"), recursive=True)
        if not ev:
            continue
        key = max(os.path.getmtime(f) for f in ev)
        if (cache.get(r) or {}).get("key") == key:
            continue
        if now - key < 600 and r in cache and now - _vl_last.get(r, 0) < 180:
            continue
        stale.append((r, key))
    if stale and not _vl_busy:
        _vl_busy = True
        for r, _ in stale:
            _vl_last[r] = now
        threading.Thread(target=_vl_refresh, args=(stale,), daemon=True).start()
    return {r: (cache.get(r) or {}).get("epochs", []) for r in runs}


_metric_cache = {}        # run -> (events mtime, read time, data)
_metric_busy = set()
_metric_lock = threading.Lock()


def _read_metrics(run_full, d, key):
    try:
        r = subprocess.run([VENV_PY, os.path.join(TRAIN, "scripts", "tb_scalars.py"), "--all", d],
                           capture_output=True, text=True, timeout=600)
        data = json.loads(r.stdout or "{}").get(run_full, {})
    except (OSError, subprocess.SubprocessError, ValueError):
        data = None
    with _metric_lock:
        if data is not None:
            _metric_cache[run_full] = (key, time.time(), data)
        _metric_busy.discard(run_full)


def train_metrics(run_full):
    """all val/ scalars of one training run per epoch. Reading the event files takes up to a
    minute, so it runs in a background thread: the cached values come back at once
    (refreshed when the files changed, at most every 10 min; validation runs once per epoch).
    RUN-ema / RUN-swa (the averaged weights of an --avg run, listed as runs of their own): the main
    run's val_ema/ or val_swa/ values, under the usual val/ names."""
    if not re.match(r"^[\w.\-]+$", run_full or ""):
        return {}
    m = re.match(r"^(.+)-(ema|swa)$", run_full)
    if m:
        r = train_metrics(m.group(1))
        if r.get("metrics"):
            pre = f"val_{m.group(2)}/"
            r = dict(r, metrics={"val/" + k[len(pre):]: v for k, v in r["metrics"].items() if k.startswith(pre)})
        return r
    d = os.path.join(LIGHTNING, run_full)
    ev = glob.glob(os.path.join(d, "**", "events.*"), recursive=True)
    if not ev:
        return {}
    # re-read when an epoch has finished (a new .quant: the validation is written before the
    # export), not on every change of the event files (training values every 50 steps)
    nq = len(glob.glob(os.path.join(NETS, glob.escape(run_full) + "_[0-9]*.quant")))
    # finished epochs: exported nets, or epoch checkpoints (also counts runs without an export)
    nq = max(nq, len(glob.glob(os.path.join(NETS, glob.escape(run_full) + "_ckpt", "epoch=*.ckpt"))))
    key = (nq, os.path.isdir(os.path.join(NETS, run_full + "_ckpt")))
    with _metric_lock:
        c = _metric_cache.get(run_full)
        stale = not c or c[0] != key
        # the validation of an epoch can reach the event file a little after its .quant (the
        # writer flushes later): while the data has fewer epochs than there are nets and the
        # file changed since the last read, read again (at most once a minute)
        if c and not stale and c[2] is not None:
            got = max((len(v) for k, v in c[2].items() if k.startswith("val/")), default=0)
            if got < nq and max(os.path.getmtime(f) for f in ev) > c[1] and time.time() - c[1] > 60:
                stale = True
        if stale and run_full not in _metric_busy:
            _metric_busy.add(run_full)
            threading.Thread(target=_read_metrics, args=(run_full, d, key), daemon=True).start()
        return {"metrics": c[2] if c else None, "loading": run_full in _metric_busy, "read": c[1] if c else None}


# ---------------- trash bin for runs (soft delete) ----------------
TRASH = os.path.join(TRAIN, "Trash")
EXP_LOGS_DIR = os.path.join(TRAIN, "exp_logs")


def run_files(key):
    """everything of a run (key = Networks name without epoch, e.g. value2048_b32_998.5M):
    epoch nets, checkpoint folder, TensorBoard logs, and the training log of its name
    (only if no other run of that name remains)"""
    m = re.match(r"(.+)_([\d.]+)M$", key)
    name = m.group(1) if m else key
    files = sorted(glob.glob(os.path.join(NETS, glob.escape(key) + "_[0-9]*.quant")))
    for p in (os.path.join(NETS, key + "_ckpt"), os.path.join(LIGHTNING, key), os.path.join(NETS, key + ".scheme")):
        if os.path.exists(p):
            files.append(p)
    others = [p for p in glob.glob(os.path.join(NETS, glob.escape(name) + "_*M_*")) if not os.path.basename(p).startswith(key + "_")]
    log = os.path.join(EXP_LOGS_DIR, name + ".log")
    if os.path.exists(log) and not others:
        files.append(log)
    return name, files


def trash_run(key):
    name, files = run_files(key)
    if not files:
        raise ValueError(f"nothing found for {key}")
    dest = os.path.join(TRASH, time.strftime("%Y%m%d-%H%M%S") + "_" + key)
    os.makedirs(dest)
    moved = []
    for p in files:
        rel = os.path.relpath(p, TRAIN)
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        os.rename(p, os.path.join(dest, rel))   # same file system: a move, nothing is copied
        moved.append(rel)
    write_json(os.path.join(dest, "manifest.json"), dict(run=key, name=name, when=time.time(), files=moved))
    return len(moved)


def trash_list():
    out = []
    for d in sorted(glob.glob(os.path.join(TRASH, "*")), reverse=True):
        m = read_json(os.path.join(d, "manifest.json"), None)
        if m:
            out.append(dict(id=os.path.basename(d), run=m["run"], when=m["when"], files=m["files"],
                            nets=sum(1 for f in m["files"] if f.endswith(".quant"))))
    return out


def restore_run(tid):
    d = os.path.join(TRASH, os.path.basename(tid))
    m = read_json(os.path.join(d, "manifest.json"), None)
    if not m:
        raise ValueError("not in the trash")
    clash = [f for f in m["files"] if os.path.exists(os.path.join(TRAIN, f))]
    if clash:
        raise ValueError("already exists again: " + ", ".join(clash[:3]))
    for f in m["files"]:
        os.makedirs(os.path.dirname(os.path.join(TRAIN, f)), exist_ok=True)
        os.rename(os.path.join(d, f), os.path.join(TRAIN, f))
    shutil.rmtree(d)
    return m["run"]


def runs_without_nets(known):
    """trainings that left no net (stopped before the first epoch): checkpoint folders and
    training logs without .quant files, so their names can be freed via the trash"""
    out = {}
    for d in glob.glob(os.path.join(NETS, "*_ckpt")):
        key = os.path.basename(d)[:-5]
        if key not in known:
            out[key] = os.path.getmtime(d)
    for lg in glob.glob(os.path.join(EXP_LOGS_DIR, "*.log")):
        name = os.path.basename(lg)[:-4]
        if any(k == name or k.startswith(name + "_") for k in list(known) + list(out)):
            continue
        try:
            if "training positions from" not in open(lg, errors="ignore").read(4000):
                continue
        except OSError:
            continue
        out[name] = os.path.getmtime(lg)
    return [dict(run=k, kind="other", empty=True, mtime=mt, files=[]) for k, mt in out.items()]


def nets():
    """runs in Training/Networks (grouped by run prefix) + the embedded nets"""
    cache = read_json(EVAL_CACHE, {})
    runs = {}
    for p in glob.glob(os.path.join(NETS, "*.quant")):
        m = re.match(r"(.+)_(\d+)\.quant$", os.path.basename(p))
        run, ep = (m.group(1), int(m.group(2))) if m else (os.path.basename(p)[:-6], -1)
        runs.setdefault(run, []).append((ep, p))
    out = []
    for run, files in runs.items():
        files.sort()
        kind = net_kind(files[-1][1])
        arch = quant_arch(files[-1][1])
        out.append(dict(run=run, kind=kind, l1=arch[1] if arch else None, buckets=net_scheme(files[-1][1]) if arch else None,
                        mtime=max(os.path.getmtime(p) for _, p in files),
                        files=[dict(epoch=e, path=p, eval=(cache.get(p) or {}).get("metrics")) for e, p in files]))
    # value nets: validation loss per epoch from the training's TensorBoard log
    vl = val_losses([r["run"] for r in out if r["kind"] == "value"])
    for r in out:
        if r["kind"] == "value":
            ep = {e[0]: e for e in vl.get(r["run"], [])}
            for f in r["files"]:
                e = ep.get(f["epoch"])
                if e:
                    for k, v in zip(VALUE_KEYS, e[1:]):
                        f[k] = v
    for kind, f in EMBEDDED.items():
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            entry = dict(epoch=-1, path=p, eval=(cache.get(p) or {}).get("metrics"))
            same = None  # the identical file in Networks: the embedded net's run and epoch
            try:
                h, size = file_hash(p), os.path.getsize(p)
                for r in out:
                    for x in r["files"]:
                        if os.path.getsize(x["path"]) == size and file_hash(x["path"]) == h:
                            same = (r["run"], x)
                            break
                    if same:
                        break
            except OSError:
                pass
            if same:
                # the embedded net is an epoch of a run: mark that run instead of a second row
                r = next(r for r in out if r["run"] == same[0])
                same[1]["embedded"] = True
                if not same[1]["eval"]:
                    same[1]["eval"] = entry["eval"]
                r.update(embedded=True, embedded_file=same[1], embedded_name=f[:-6])
                continue
            out.append(dict(run=f[:-6] + " (embedded)", kind=kind, mtime=os.path.getmtime(p), embedded=True,
                            files=[entry], embedded_file=entry, embedded_name=f[:-6]))
    out += runs_without_nets({r["run"] for r in out})
    if eval_unavailable():
        add_training_validation(out)
    out.sort(key=lambda r: (not r.get("embedded"), -r["mtime"]))
    return out


# TensorBoard tag (after "val/") -> key of the engine evaluation (same mapping as the page's EVAL_KEY)
TB_TO_EVAL = {"regret_mean": "regret", "top1_tie_aware": "top1_tie10", "blunder_rate": "blunder50",
              "confidence": "pmax", "pred_entropy": "entropy"}


def add_training_validation(out):
    """where the automatic evaluation cannot run (rented GPU machine): fill the missing results from the
    training's own validation (TensorBoard, same integer arithmetic as the engine; the cached values of
    train_metrics, read in the background). eval_src names the validation file, which can differ between
    runs (e.g. the 9+ file of the 4B run): values are only comparable within the same file."""
    vals = {}
    try:
        q = read_json(os.path.join(TRAIN, "job_queue.json"), [])
        for j in (q if isinstance(q, list) else q.get("jobs", [])):
            if j.get("kind") == "train" and j.get("val"):
                vals[j["name"]] = os.path.basename(j["val"])
    except Exception:
        pass
    for r in out:
        if r.get("kind") not in ("policy", "value") or all(f.get("eval") for f in r["files"]):
            continue
        met = (train_metrics(r["run"]) or {}).get("metrics") or {}
        if not met:
            continue
        base = re.sub(r"(-ema|-swa)$", "", r["run"])
        name = re.sub(r"_[\d.]+M$", "", base)
        src = "training validation" + (f" ({vals[name]})" if name in vals else "")
        for f in r["files"]:
            if f.get("eval"):
                continue
            ev = {TB_TO_EVAL.get(k[4:], k[4:]): dict(map(tuple, v)).get(f["epoch"]) for k, v in met.items() if k.startswith("val/")}
            ev = {k: v for k, v in ev.items() if v is not None}
            if ev:
                f["eval"], f["eval_src"] = ev, src


def parse_policy_eval(text):
    for line in text.splitlines():
        if line.startswith("policy_eval"):
            t = line.split()[1:]
            out = {}
            for k, v in zip(t[0::2], t[1::2]):
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
            return out or None
    return None


def parse_value_eval(text):
    for line in text.splitlines():
        if line.startswith("value_eval"):
            t = line.split()[1:]
            out = {}
            for k, v in zip(t[0::2], t[1::2]):
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
            return out or None
    return None


# ---------------- automatic evaluation of every loadable net ----------------
ENGINE_BIN = os.path.join(ROOT, "cmake-build-debug", "MainEngine-avx512")
auto_state = {"current": None, "pending": 0, "done": 0, "unavailable": None}


def eval_unavailable():
    """why the automatic evaluation cannot run here (e.g. a rented GPU machine without an engine build
    or without the common validation file), else None"""
    if not os.path.exists(DEFAULT_VAL):
        return "no automatic evaluation on this machine (validation file missing)"
    if not os.path.exists(ENGINE_BIN) and not os.path.exists(os.path.join(ROOT, "CMakeLists.txt")):
        return "no automatic evaluation on this machine (no engine build)"
    return None


def pending_evals():
    """loadable nets without a current result (file changed or never evaluated), newest first;
    files younger than 60 s are skipped (a training may still be writing them)"""
    cache = read_json(EVAL_CACHE, {})
    out = []
    now = time.time()
    for r in nets():
        if r["kind"] not in ("policy", "value"):
            continue
        for f in r["files"]:
            p = f["path"]
            try:
                mt = os.path.getmtime(p)
            except OSError:
                continue
            c = cache.get(p)
            if now - mt < 60 or (c and abs(c.get("mtime", 0) - mt) < 1 and c.get("val") == DEFAULT_VAL and c.get("metrics")):
                continue
            if eval_binary(p) is None:   # L1 without an engine build: TensorBoard values only
                continue
            if c and c.get("error") and abs(c.get("mtime", 0) - mt) < 1 and time.time() - c.get("when", 0) < 3600:
                continue                 # failed recently: retry after an hour, not in a loop
            out.append((not r.get("embedded"), -mt, p, r["kind"], mt))
    out.sort()
    return [(p, k, mt) for _, _, p, k, mt in out]


def evaluate_file(path, kind, mtime):
    """engine int8 evaluation on the common validation set, lowest CPU priority"""
    exe = eval_binary(path) or ENGINE_BIN
    if not os.path.exists(exe):   # bucket-scheme build (MainEngine-avx512-vbN / -pbN): build it once
        subprocess.run(["nice", "-n", "19", "cmake", "--build", ".", "--target", os.path.basename(exe), "-j", "8"],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800)
    if kind == "policy":
        cmd = [exe, "--policy_file", path, "--policy_scale", "2.24", "--policy_eval", DEFAULT_VAL]
    else:
        cmd = [exe, "--value_file", path, "--value_regret", DEFAULT_VAL]
    r = subprocess.run(["nice", "-n", "19"] + cmd, capture_output=True, text=True, timeout=1800)
    m = parse_policy_eval(r.stdout) if kind == "policy" else parse_value_eval(r.stdout)
    cache = read_json(EVAL_CACHE, {})
    cache[path] = dict(mtime=mtime, val=DEFAULT_VAL, kind=kind, metrics=m, when=time.time(), auto=True,
                       error=None if m else (r.stderr or r.stdout)[-300:])
    write_json(EVAL_CACHE, cache)
    return m


def auto_eval_loop():
    while True:
        try:
            auto_state["unavailable"] = eval_unavailable()
            if auto_state["unavailable"]:
                auto_state["current"], auto_state["pending"] = None, 0
                time.sleep(300)
                continue
            todo = pending_evals()
            auto_state["pending"] = len(todo)
            if not todo:
                auto_state["current"] = None
                time.sleep(60)
                continue
            p, k, mt = todo[0]
            auto_state["current"] = p
            evaluate_file(p, k, mt)
            auto_state["done"] += 1
        except Exception as e:
            print(time.strftime("%F %T"), "auto eval error:", e, flush=True)
            auto_state["current"] = None
            time.sleep(60)


def store_eval(path, val, logtext):
    m = parse_policy_eval(logtext)
    if not m:
        return False
    cache = read_json(EVAL_CACHE, {})
    cache[path] = dict(mtime=os.path.getmtime(path) if os.path.exists(path) else 0, val=val, metrics=m,
                       when=time.time())
    write_json(EVAL_CACHE, cache)
    return True


# ---------------- test suite ----------------
def parse_suite(text):
    rows = []
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)k nodes: solved (\d+)/(\d+) \(loss <= \d+\), mean loss ([\d.]+)", line)
        if m:
            rows.append(dict(budget=int(m.group(1)) * 1000, solved=int(m.group(2)), total=int(m.group(3)),
                             mean_loss=float(m.group(4))))
    return rows


def store_suite(job, logtext):
    res = read_json(SUITE_RESULTS, [])
    table = "\n".join(l for l in logtext.splitlines() if not l.startswith("Traceback"))[-6000:]
    res.append(dict(name=job["name"], options=job.get("options", []), binary=job.get("binary"), when=time.time(),
                    summary=parse_suite(logtext), text=table, git=job.get("git")))
    write_json(SUITE_RESULTS, res[-200:])


def suite_results():
    return list(reversed(read_json(SUITE_RESULTS, [])))[:60]


# ---------------- build ----------------
def bench_expected():
    try:
        return int(open(BENCH_EXPECTED).read().strip())
    except (OSError, ValueError):
        return 1291231


def store_build(job, logtext):
    benches = {}
    for m in re.finditer(r"== bench (\S+)\n(?:.*\n)*?bench nodes (\d+)", logtext):
        benches[m.group(1)] = int(m.group(2))
    ok_build = "BUILD OK" in logtext
    exp = bench_expected()
    write_json(BUILD_STATUS, dict(when=time.time(), build_ok=ok_build, benches=benches, expected=exp,
                                  bench_ok=ok_build and bool(benches) and all(v == exp for v in benches.values()),
                                  git=job.get("git"), log=job.get("log"), tail=logtext.splitlines()[-25:]))


def build_status():
    b = read_json(BUILD_STATUS, None)
    out = dict(last=b, expected=bench_expected(), binaries={})
    for name in ("MainEngine-avx512", "MainEngine-vnni", "MainEngine"):
        p = os.path.join(ROOT, "cmake-build-debug", name)
        if os.path.exists(p):
            out["binaries"][name] = os.path.getmtime(p)
    # binaries newer than the last bench: rebuilt outside the page, not checked
    if b:
        out["stale"] = any(t > b["when"] + 5 for t in out["binaries"].values())
    return out


# ---------------- machine monitor ----------------
class Machine:
    """CPU per process group (data run, jobs), GPU, RAM, disk; sampled every 5 s in a thread"""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.lock = threading.Lock()
        self.prev = None
        self.data = {}
        self.history = []  # one sample per minute, last 3 h
        self.ncpu = os.cpu_count() or 1
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def ticks():
        """{pid: (pgid, ppid, cpu ticks incl. finished children)}, busy and total jiffies"""
        out = {}
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                out[int(pid)] = (int(f[2]), int(f[1]), sum(int(x) for x in f[11:15]))
            except (OSError, IndexError, ValueError):
                continue
        c = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        total = sum(c)
        busy = total - c[3] - c[4]  # minus idle, iowait
        return out, busy, total

    def trees(self, jobs, procs):
        """job name -> set of pids (the job and all its descendants; the data run = its group)"""
        kids = {}
        for pid, (pg, pp, t) in procs.items():
            kids.setdefault(pp, []).append(pid)
        out = {}
        try:
            g = int(open(os.path.join(self.run_dir, ".pgid")).read())
            out["data run (generation)"] = {pid for pid, v in procs.items() if v[0] == g}
        except (OSError, ValueError):
            pass
        for j in jobs:
            if j.get("running") and j["pid"] in procs:
                name = {"sprt": "SPRT ", "spsa": "SPSA ", "train": "training "}[j["kind"]] + j["name"]
                tree, stack = set(), [j["pid"]]
                while stack:
                    p = stack.pop()
                    if p not in tree:
                        tree.add(p)
                        stack += kids.get(p, [])
                out[name] = tree
        return out

    @staticmethod
    def gpu():
        try:
            r = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                                "temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            v = [x.strip() for x in r.stdout.strip().split("\n")[0].split(",")]
            num = lambda x: float(x) if re.match(r"^[\d.]+$", x) else None
            return dict(name=v[0], util=num(v[1]), mem_used=num(v[2]), mem_total=num(v[3]), temp=num(v[4]),
                        power=num(v[5]), power_limit=num(v[6]))
        except (OSError, subprocess.SubprocessError, IndexError):
            return None

    @staticmethod
    def mem():
        m = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            m[k] = int(v.split()[0]) * 1024
        return dict(total=m["MemTotal"], available=m["MemAvailable"], swap_used=m["SwapTotal"] - m["SwapFree"])

    @staticmethod
    def disks():
        out = []
        for label, p in (("C: (training data)", "/mnt/c"), ("WSL (/home)", "/home")):
            try:
                u = shutil.disk_usage(p)
                out.append(dict(label=label, path=p, total=u.total, used=u.used, free=u.free))
            except OSError:
                pass
        return out

    def loop(self):
        """CPU per job = growth of the summed ticks of its process tree (finished children are
        included through cutime of their parent, so short-lived match processes count fully)"""
        last_hist = 0
        while True:
            try:
                procs, busy, total = self.ticks()
                jobs = rs.collect_jobs({})
                cum = {name: sum(procs[p][2] for p in tree) for name, tree in self.trees(jobs, procs).items()}
                if self.prev:
                    pcum, pbusy, ptotal = self.prev
                    dt = max(1, total - ptotal)
                    groups = [dict(name=k, cpu=100 * self.ncpu * max(0, v - pcum.get(k, v)) / dt) for k, v in cum.items()]
                    wsl = 100 * (busy - pbusy) / dt
                    named = sum(g["cpu"] for g in groups)
                    groups.append(dict(name="other WSL processes", cpu=max(0, wsl * self.ncpu - named)))
                    groups.sort(key=lambda g: -g["cpu"])
                    g = self.gpu()
                    with self.lock:
                        self.data = dict(updated=time.time(), ncpu=self.ncpu, groups=groups, wsl_cpu=wsl,
                                         gpu=g, mem=self.mem(), disks=self.disks())
                        if time.time() - last_hist >= 60:
                            last_hist = time.time()
                            self.history.append([time.time(), round(wsl, 1), g and g["util"], g and g["temp"]])
                            self.history = self.history[-180:]
                self.prev = (cum, busy, total)
            except Exception as e:
                print(time.strftime("%F %T"), "machine monitor error:", e, flush=True)
            time.sleep(5)

    def snapshot(self):
        with self.lock:
            return dict(self.data, history=list(self.history))
