"""Engine tab of the control page: runs MainEngine directly (not through the queue).

  GET  /api/engine/info               builds, nets, game sources
  GET  /api/engine/games?src=FILE     the games of a PDN / .games file (list)
  GET  /api/engine/game?src=FILE&i=N  one game: start FEN, moves, FEN after every ply
  GET  /api/engine/task?id=ID         state of a search / perft / game analysis
  POST /api/engine/parse   {text}     a pasted PDN, a move list or a FEN -> game
  POST /api/engine/analyze {fen,...}  legal moves, policy probabilities, static eval (direct answer)
  POST /api/engine/search  {fen, ms, nodes, depth, multipv, threads, ...}   -> task id
  POST /api/engine/perft   {fen, depth, threads, hash, divide}              -> task id
  POST /api/engine/game    {fen, moves, ms, threads, ...}  every position of a game -> task id
  POST /api/engine/stop    {id}

Only one engine task runs at a time: a new one stops the previous one.
"""
import glob
from collections import OrderedDict
import os
import re
import subprocess
import threading
import time

import checkers_pdn as cp
import dh_catalog as cat

ROOT = os.environ.get("DH_ROOT", "/home/leaguerobin/DarkHorse")   # DH_ROOT: e.g. a rented GPU machine
BUILD_DIR = os.path.join(ROOT, "cmake-build-debug")
NETS = os.path.join(ROOT, "Training", "Networks")
GAME_DIRS = ["/mnt/c/Users/leagu/Documents/Martin Fierz/CheckerBoard/games/matches",
             os.path.join(ROOT, "Training", "sprt_games")]
START = "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12"
BUILDS = [("avx512", "MainEngine-avx512"), ("vnni", "MainEngine-vnni"), ("avx2", "MainEngine")]


class Bad(Exception):
    pass


# ---------------------------------------------------------------- helpers
def engine(build):
    for k, f in BUILDS:
        if k == (build or "avx512") and os.path.exists(os.path.join(BUILD_DIR, f)):
            return os.path.join(BUILD_DIR, f)
    for _, f in BUILDS:
        if os.path.exists(os.path.join(BUILD_DIR, f)):
            return os.path.join(BUILD_DIR, f)
    raise Bad("no engine build in cmake-build-debug")


FEN_RE = re.compile(r"^[BW]:[WB][K\d,]*:[WB][K\d,]*$")


def check_fen(fen):
    fen = (fen or START).strip().rstrip(".")
    if not FEN_RE.match(fen.replace(" ", "")):
        raise Bad(f"not a FEN: {fen[:60]}")
    return fen.replace(" ", "")


_building = set()


def engine_for(f):
    """the engine build for the request: the chosen build, or the bucket-scheme build that the
    chosen value / policy net needs (MainEngine-avx512-vbN / -pbN, built in the background)"""
    need = []
    for key in ("value_file", "policy_file"):
        if f.get(key):
            p = os.path.join(NETS, os.path.basename(f[key]))
            exe = cat.eval_binary(p)
            if exe is None and cat.quant_arch(p):
                raise Bad(f"{os.path.basename(p)}: no engine build for this net width (L1)")
            if exe and os.path.basename(exe) != "MainEngine-avx512":
                need.append(os.path.basename(exe))
    if not need:
        return engine(f.get("build"))
    if len(need) > 1:
        raise Bad("value and policy net both use another bucket scheme: no engine build for that combination")
    exe = os.path.join(BUILD_DIR, need[0])
    if not os.path.exists(exe):
        if need[0] not in _building:
            _building.add(need[0])
            def build(t=need[0]):
                try:
                    subprocess.run(["nice", "-n", "5", "cmake", "--build", ".", "--target", t, "-j", "8"], cwd=ROOT,
                                   capture_output=True, timeout=1800)
                finally:
                    _building.discard(t)
            threading.Thread(target=build, daemon=True).start()
        raise Bad(f"this net needs the engine build {need[0]}: it is being built (1-2 min), try again then")
    return exe


def net_opts(f):
    """--policy_file / --value_file / --policy_scale from the request (only nets in Networks/)"""
    out = []
    for key, opt in (("policy_file", "--policy_file"), ("value_file", "--value_file")):
        v = f.get(key)
        if v:
            p = os.path.realpath(os.path.join(NETS, os.path.basename(v)))
            if not os.path.exists(p) or not p.endswith(".quant"):
                raise Bad(f"{key}: no such net {v}")
            out += [opt, p]
    if f.get("policy_scale"):
        out += ["--policy_scale", f"{float(f['policy_scale']):g}"]
    return out


def num(v, lo, hi, what, typ=int, default=None):
    if v in (None, ""):
        if default is None:
            raise Bad(f"{what} missing")
        return default
    try:
        x = typ(v)
    except (TypeError, ValueError):
        raise Bad(f"{what}: not a number")
    if not lo <= x <= hi:
        raise Bad(f"{what}: {lo}..{hi}")
    return x


def replay(fen, moves):
    """FEN after every ply (fens[0] = start) and the moves in "a-b" form; raises Bad at an illegal move"""
    side, b = cp.parse_fen(fen)
    try:   # an ambiguous a-b capture is resolved by the later moves (replay_moves)
        after = cp.replay_moves(side, b, list(moves))
    except ValueError as e:
        i = e.args[0] if e.args and isinstance(e.args[0], int) else 0
        raise Bad(f"move {i + 1} ({moves[i] if i < len(moves) else '?'}): {e.args[-1]}")
    fens = [cp.to_fen(side, b)] + [cp.to_fen(s, x) for s, x in after]
    return fens, [cp.norm(m) for m in moves]


def game_obj(fen, moves, **meta):
    fen = check_fen(fen)
    fens, moves = replay(fen, moves)
    return dict(meta, fen=fen, moves=moves, fens=fens)


# ---------------------------------------------------------------- game files
_games_cache = {}


def game_sources():
    out = []
    for d in GAME_DIRS:
        for p in sorted(glob.glob(os.path.join(d, "*.pdn")) + glob.glob(os.path.join(d, "*.games"))):
            out.append(dict(path=p, name=os.path.basename(p), dir=os.path.basename(d), mtime=os.path.getmtime(p)))
    return out


def load_games(src):
    if src not in {s["path"] for s in game_sources()}:
        raise Bad("unknown game file")
    mt = os.path.getmtime(src)
    c = _games_cache.get(src)
    if c and c[0] == mt:
        return c[1]
    games = []
    if src.endswith(".pdn"):
        for g in cp.parse_pdn(src):
            games.append(dict(label=f"{g['black']} – {g['white']}", event=g["event"], result=g["result"],
                              fen=g["fen"], moves=g["moves"]))
    else:  # Train --games_out: FEN;e<first engine>;moves;result of engine 1
        for line in open(src):
            parts = line.rstrip("\n").split(";")
            if len(parts) != 4:
                continue
            fen, first, moves, res = parts
            e1_black = first == "e1"   # engine 1 moved first = Black
            outcome = {"1": "won", "0": "lost", "1/2": "draw"}.get(res, "?")
            games.append(dict(label=f"engine 1 {'Black' if e1_black else 'White'}",
                              event=os.path.basename(src), result=f"engine 1 {outcome}", outcome=outcome,
                              fen=fen, moves=moves.split()))
    _games_cache[src] = (mt, games)
    return games


def list_games(src):
    return [dict(i=i, label=g["label"], event=g["event"], result=g["result"], outcome=g.get("outcome"), plies=len(g["moves"]))
            for i, g in enumerate(load_games(src))]


def parse_text(text):
    """pasted PDN (first game), a FEN, or a move list ("11-15 23-19 ..." with or without numbers)"""
    t = (text or "").strip()
    if not t:
        raise Bad("nothing to read")
    if "[" in t:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".pdn", delete=False) as f:
            f.write(t if t.lstrip().startswith("[Event") else '[Event "pasted"]\n' + t)
        try:
            gs = cp.parse_pdn(f.name)
        finally:
            os.unlink(f.name)
        if not gs:
            raise Bad("no game in the PDN")
        g = gs[0]
        return game_obj(g["fen"], g["moves"], label=f"{g['black']} – {g['white']}", result=g["result"])
    one = t.replace(" ", "")
    if FEN_RE.match(one.rstrip(".")):
        return game_obj(one, [], label="position")
    moves = re.findall(r"\b\d+(?:[x-]\d+)+\b", re.sub(r"\{.*?\}", " ", t, flags=re.S))
    if not moves:
        raise Bad("neither a FEN, a PDN nor moves like 11-15 23-19")
    return game_obj(START, moves, label="pasted moves")


# ---------------------------------------------------------------- direct analysis
class _Analyzer:
    """a running `MainEngine --analyze` (FENs on stdin, one JSON line each): no process
    start and net decoding per request (~230 ms -> ~0.1 ms)"""

    def __init__(self, cmd, exe):
        self.cmd, self.exe, self.mtime = cmd, exe, os.path.getmtime(exe)
        self.lock = threading.Lock()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self.used = time.time()

    def alive(self):
        try:
            return self.p.poll() is None and os.path.getmtime(self.exe) == self.mtime  # rebuilt: restart
        except OSError:
            return False

    def ask(self, fen):
        with self.lock:
            self.used = time.time()
            self.p.stdin.write(fen + "\n")
            self.p.stdin.flush()
            return self.p.stdout.readline()

    def close(self):
        try:
            self.p.stdin.write("terminate\n")
            self.p.stdin.flush()
        except OSError:
            pass
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()


_analyzers = {}
_alock = threading.Lock()


def _analyzer(f):
    exe = engine_for(f)
    cmd = [exe, "--analyze"] + net_opts(f)
    key = " ".join(cmd)
    with _alock:
        a = _analyzers.get(key)
        if a and not a.alive():
            a.close()
            a = None
        if a is None:
            while len(_analyzers) >= 4:  # keep a few combinations of build / nets
                old = min(_analyzers, key=lambda k: _analyzers[k].used)
                _analyzers.pop(old).close()
            a = _analyzers[key] = _Analyzer(cmd, exe)
        return a


_ana_cache = OrderedDict()   # (engine, nets, fen) -> answer: the analysis is deterministic
_ana_lock = threading.Lock()


def _mt(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0


def analyze(f):
    """static eval + policy / child values of a position; answers are kept (LRU, 20,000 positions),
    keyed by the engine build and the net files including their modification times"""
    import copy
    fen = check_fen(f.get("fen"))
    exe, no = engine_for(f), net_opts(f)
    key = (exe, _mt(exe), tuple(no), tuple(_mt(x) for x in no if x.endswith(".quant")), fen)
    with _ana_lock:
        d = _ana_cache.get(key)
        if d is not None:
            _ana_cache.move_to_end(key)
            return copy.deepcopy(d)
    d = _analyze(f, fen)
    with _ana_lock:
        _ana_cache[key] = copy.deepcopy(d)
        while len(_ana_cache) > 20000:
            _ana_cache.popitem(last=False)
    return d


def _analyze(f, fen):
    import json
    line = ""
    for attempt in range(2):  # a dead process (e.g. rebuilt binary) is replaced once
        a = _analyzer(f)
        try:
            line = a.ask(fen)
        except (OSError, ValueError):
            line = ""
        if line.startswith("{"):
            break
        with _alock:
            if _analyzers.get(" ".join(a.cmd)) is a:
                _analyzers.pop(" ".join(a.cmd)).close()
    if not line.startswith("{"):
        raise Bad("engine did not answer")
    d = json.loads(line)
    for m in d["moves"]:
        m["move"] = f"{m['from']}{'x' if m['captures'] else '-'}{m['to']}"
    return d


def net_move(f):
    """the nets' move without a search: quiet positions -> the policy net (top move or sampled
    with its probabilities), captures -> the value net (the capture whose resulting position
    is worst for the opponent, static eval); a single legal move is played directly"""
    import random
    d = analyze(f)
    moves = d["moves"]
    if not moves:
        return dict(move=None, reason="no legal moves", side=d["side"])
    if len(moves) == 1:
        m = moves[0]
        return dict(move=f"{m['from']}-{m['to']}", reason="only legal move", side=d["side"])
    if d["policy"]:
        if f.get("mode") == "sample":
            m = random.choices(moves, weights=[x["prob"] for x in moves])[0]
            how = "sampled from the policy"
        else:
            m = max(moves, key=lambda x: x["prob"])
            how = "policy top move"
        return dict(move=f"{m['from']}-{m['to']}", reason=f"{how} ({100 * m['prob']:.1f} %)", side=d["side"])
    side, b = cp.parse_fen(d["fen"])
    best = None
    for m in moves:
        mv = f"{m['from']}-{m['to']}"
        s2, b2 = cp.apply(side, b, mv)
        v = analyze(dict(f, fen=cp.to_fen(s2, b2)))["value"]  # from the opponent's view
        if best is None or v < best[0]:
            best = (v, mv)
    return dict(move=best[1], reason=f"capture chosen by the value net (opponent's eval afterwards {best[0]:+d})",
                side=d["side"])


# ---------------------------------------------------------------- tasks
TASKS = {}
_tlock = threading.Lock()
INFO_RE = re.compile(r"info depth (\d+) multipv (\d+) score (-?\d+) time ([\d.]+) nodes (\d+) nps (\d+)\S* pv (.*)")


def parse_info(line):
    m = INFO_RE.match(line.strip())
    if not m:
        return None
    return dict(depth=int(m[1]), multipv=int(m[2]), score=int(m[3]), time=float(m[4]), nodes=int(m[5]),
                nps=int(m[6]) * 1000, pv=m[7].split())


def last_complete(infos):
    """the lines of the deepest iteration that has all its multipv lines"""
    if not infos:
        return []
    k = max(i["multipv"] for i in infos)
    by = {}
    for i in infos:
        by.setdefault(i["depth"], {})[i["multipv"]] = i
    for d in sorted(by, reverse=True):
        if len(by[d]) == k:
            return [by[d][j] for j in sorted(by[d])]
    return list(by[max(by)].values())


def new_task(kind, params):
    with _tlock:
        for t in TASKS.values():  # one engine task at a time
            if t["state"] == "running":
                t["stop"] = True
                p = t.get("proc")
                if p and p.poll() is None:
                    p.terminate()
        tid = f"t{int(time.time() * 1000)}"
        t = dict(id=tid, kind=kind, params=params, state="running", started=time.time(), stop=False, lines=[], error=None)
        TASKS[tid] = t
        for old in sorted(TASKS)[:-20]:
            TASKS.pop(old, None)
    return t


def run_proc(t, cmd, on_line=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    t["proc"] = p
    for line in p.stdout:
        if t["stop"]:
            break
        line = line.rstrip("\n")
        if on_line:
            on_line(line)
    if p.poll() is None:
        p.terminate()
    p.wait()
    t["proc"] = None
    return p.returncode


def finish(t, fn):
    def body():
        try:
            fn()
            t["state"] = "stopped" if t["stop"] else "done"
        except Bad as e:
            t["state"], t["error"] = "error", str(e)
        except Exception as e:  # noqa
            t["state"], t["error"] = "error", f"{type(e).__name__}: {e}"
        t["ended"] = time.time()
    threading.Thread(target=body, daemon=True).start()


def search_cmd(f, fen, multipv=None):
    cmd = [engine_for(f), "--search", "--position", fen,
           "--time", str(num(f.get("ms"), 1, 3_600_000, "time (ms)", default=2000)),
           "--multipv", str(multipv or num(f.get("multipv"), 1, 40, "multipv", default=3)),
           "--threads", str(num(f.get("threads"), 1, 64, "threads", default=4)),
           "--hash_size", str(num(f.get("hash"), 1, 8192, "hash (MB)", default=256))]
    if f.get("nodes"):
        cmd += ["--nodes", str(num(f.get("nodes"), 1, 10**12, "nodes"))]
    if f.get("depth"):
        cmd += ["--depth", str(num(f.get("depth"), 1, 256, "depth"))]
    return cmd + net_opts(f)


def start_search(f):
    fen = check_fen(f.get("fen"))
    cmd = search_cmd(f, fen)
    t = new_task("search", dict(fen=fen, **{k: f.get(k) for k in ("ms", "nodes", "depth", "multipv", "threads")}))
    t["infos"], t["best"] = [], None

    def line(l):
        i = parse_info(l)
        if i:
            t["infos"].append(i)
        elif l.startswith("bestmove"):
            x = l.split()
            t["best"] = dict(move=x[1], score=int(x[3]) if len(x) > 3 else None)
    finish(t, lambda: run_proc(t, cmd, line))
    return t["id"]


def start_perft(f):
    fen = check_fen(f.get("fen"))
    depth = num(f.get("depth"), 1, 40, "depth", default=10)
    cmd = [engine(f.get("build")), "--perft", str(depth), "--position", fen,
           "--threads", str(num(f.get("threads"), 1, 64, "threads", default=8)),
           "--perft_hash", str(num(f.get("hash"), 0, 16384, "hash (MB)", default=512))]
    if f.get("divide"):
        cmd.append("--perft_divide")
    if f.get("iterative"):
        cmd.append("--perft_iterative")
    t = new_task("perft", dict(fen=fen, depth=depth, iterative=bool(f.get("iterative"))))
    t["divide"], t["result"], t["depths"], pending = [], None, [], []
    rx_div = re.compile(r"From: (\d+) To: (\d+): (\d+)")
    rx_res = re.compile(r"perft depth (\d+) nodes (\d+) time_ms (\d+) nps (\d+)")

    def line(l):
        m = rx_div.match(l.strip())
        if m:
            pending.append(dict(move=f"{int(m[1]) + 1}-{int(m[2]) + 1}", nodes=int(m[3])))
            return
        m = rx_res.search(l)
        if m:  # one result per depth (iterative) or one in total; the divide lines come before it
            r = dict(depth=int(m[1]), nodes=int(m[2]), ms=int(m[3]), nps=int(m[4]))
            t["depths"].append(r)
            t["result"] = r
            t["divide"] = list(pending)
            pending.clear()
    finish(t, lambda: run_proc(t, cmd, line))
    return t["id"]


def start_game(f):
    g = game_obj(f.get("fen") or START, f.get("moves") or [])
    plies = g["moves"]
    t = new_task("game", dict(ms=f.get("ms"), plies=len(plies)))
    t["game"], t["rows"] = g, []
    t["params"]["side"] = f.get("side") or "both"

    def body():
        for i, fen in enumerate(g["fens"]):
            if t["stop"]:
                return
            side, b = cp.parse_fen(fen)
            legal = cp.legal_moves(side, b)
            row = dict(ply=i, fen=fen, side=side, played=plies[i] if i < len(plies) else None, legal=len(legal))
            if not legal:
                row.update(result="no moves")
                t["rows"].append(row)
                continue
            if len(legal) == 1:
                row.update(forced=True, best=legal[0])
                t["rows"].append(row)
                continue
            infos = []
            run_proc(t, search_cmd(f, fen, multipv=len(legal)), lambda l: infos.append(parse_info(l)) if l.startswith("info") else None)
            lines = last_complete([x for x in infos if x])
            if not lines:
                row.update(error="no search result")
                t["rows"].append(row)
                continue
            sc = {x["pv"][0]: x["score"] for x in lines if x["pv"]}
            best = lines[0]
            row.update(best=best["pv"][0], score=best["score"], depth=best["depth"], pv=best["pv"][:12],
                       scores=sc, second=lines[1]["score"] if len(lines) > 1 else None)
            if row["played"] is not None:
                ps = sc.get(row["played"])
                row["played_score"] = ps
                row["loss"] = None if ps is None else best["score"] - ps
            # score from Black's view (Black moves first) for the graph
            row["black"] = best["score"] if side == "B" else -best["score"]
            t["rows"].append(row)
    finish(t, body)
    return t["id"]


def task_view(tid):
    t = TASKS.get(tid)
    if not t:
        raise Bad("unknown task")
    out = {k: v for k, v in t.items() if k not in ("proc", "lines", "stop")}
    out["elapsed"] = (t.get("ended") or time.time()) - t["started"]
    if t["kind"] == "search":
        out["lines"] = last_complete(t["infos"])
        out["history"] = [dict(depth=i["depth"], score=i["score"], nodes=i["nodes"], time=i["time"], nps=i["nps"])
                          for i in t["infos"] if i["multipv"] == 1]
        out.pop("infos", None)
    return out


def stop(tid):
    t = TASKS.get(tid)
    if t and t["state"] == "running":
        t["stop"] = True
        p = t.get("proc")
        if p and p.poll() is None:
            p.terminate()
    return "stopped"


def info():
    nets = []
    for p in sorted(glob.glob(os.path.join(NETS, "*.quant")), key=os.path.getmtime, reverse=True):
        k = cat.net_kind(p)
        if k in ("policy", "value"):
            nets.append(dict(file=os.path.basename(p), kind=k, mtime=os.path.getmtime(p)))
    builds = [k for k, f in BUILDS if os.path.exists(os.path.join(BUILD_DIR, f))]
    mem = 0
    try:  # memory available now (MB), for the perft hash sizes
        mem = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) // 1024
    except (OSError, AttributeError):
        pass
    return dict(builds=builds, nets=nets, sources=game_sources(), start=START, mem_available_mb=mem)


# ---------------------------------------------------------------- test suites
SUITE_DIR = os.path.join(ROOT, "Training", "testsuite")
SUITE_RESULTS = os.path.join(ROOT, "Training", "testsuite_results.json")
USER_SUITE = os.path.join(SUITE_DIR, "user.suite")


def suite_files():
    out = []
    # the suites of Training/testsuite (the mining folders hold the working copies: not listed)
    for p in sorted(glob.glob(os.path.join(SUITE_DIR, "*.suite"))):
        n = sum(1 for l in open(p, errors="ignore") if l.strip() and not l.startswith("#"))
        out.append(dict(path=p, name=os.path.relpath(p, SUITE_DIR), positions=n, mtime=os.path.getmtime(p)))
    return out


def parse_suite(path):
    """FEN;source;played;depth;move:score,... -> positions with the reference ranking"""
    out = []
    for i, line in enumerate(open(path, errors="ignore")):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split(";")
        if len(parts) != 5:
            continue
        fen, src, played, depth, moves = parts
        ref = []
        for t in moves.split(","):
            if ":" in t:
                m, v = t.rsplit(":", 1)
                try:
                    ref.append(dict(move=m, score=int(v)))
                except ValueError:
                    pass
        ref.sort(key=lambda x: -x["score"])
        cat_m = re.search(r"\[(\w+)\]\s*$", src)
        out.append(dict(i=len(out), fen=fen.strip(), source=src.strip(), category=cat_m.group(1) if cat_m else "",
                        played=played.strip(), depth=depth.strip(), ref=ref,
                        best=ref[0]["move"] if ref else None, gap=(ref[0]["score"] - ref[1]["score"]) if len(ref) > 1 else None))
    return out


def suite_results_for(path):
    """per run that tested this suite: its moves and losses per node budget, by position source"""
    runs = []
    for r in cat.read_json(SUITE_RESULTS, []) if os.path.exists(SUITE_RESULTS) else []:
        text = r.get("text") or ""
        if os.path.basename(path) not in text.splitlines()[0] if text else True:
            continue
        lines = text.splitlines()
        hdr = next((l for l in lines if l.startswith("position")), "")
        budgets = re.findall(r"(\d+k) nodes", hdr)
        per = {}
        for l in lines[lines.index(hdr) + 1:] if hdr else []:
            m = re.match(r"^(.*?)\s{2,}((?:\S+\s+-?\d+\s*)+)$", l.rstrip())
            if not m:
                continue
            toks = m.group(2).split()
            per[m.group(1).strip()] = [dict(budget=b, move=toks[2 * k], loss=int(toks[2 * k + 1]))
                                       for k, b in enumerate(budgets) if 2 * k + 1 < len(toks)]
        runs.append(dict(name=r.get("name"), when=r.get("when"), options=r.get("options"), per=per))
    return runs


def suite_view(path):
    if path not in {f["path"] for f in suite_files()}:
        raise Bad("unknown suite file")
    return dict(positions=parse_suite(path), runs=suite_results_for(path))


def suite_add(f):
    """deep reference search of a position (15 s, 8 threads, all moves) and append it to
    user.suite in the suite format; a task with progress"""
    fen = check_fen(f.get("fen"))
    side, b = cp.parse_fen(fen)
    legal = cp.legal_moves(side, b)
    if len(legal) < 2:
        raise Bad("the position has fewer than two legal moves: nothing to test")
    note = re.sub(r"[;\n]", " ", (f.get("note") or "").strip())[:80] or "Engine tab"
    played = re.sub(r"[;\s]", "", f.get("played") or "") or "-"
    ms = num(f.get("ms"), 1000, 120000, "time (ms)", default=15000)
    t = new_task("suite_add", dict(fen=fen, note=note))
    t["infos"] = []

    def body():
        def line(l):
            i = parse_info(l)
            if i:
                t["infos"].append(i)
        run_proc(t, search_cmd(dict(f, ms=ms, threads=f.get("threads") or 8), fen, multipv=len(legal)), line)
        if t["stop"]:
            return
        lines = last_complete(t["infos"])
        if len(lines) < len(legal):
            raise Bad("the reference search did not finish all moves")
        moves = ",".join(f"{x['pv'][0]}:{x['score']}" for x in sorted(lines, key=lambda x: -x["score"]))
        new = not os.path.exists(USER_SUITE)
        with open(USER_SUITE, "a") as out:
            if new:
                out.write("# FEN;source;played;reference depth;move:score,... (added on the Engine tab, "
                          f"{ms // 1000} s reference search)\n")
            out.write(f"{fen};{note} [{time.strftime('%d/%m %H:%M')}];{played};{lines[0]['depth']};{moves}\n")
        t["result"] = dict(best=lines[0]["pv"][0], score=lines[0]["score"], depth=lines[0]["depth"],
                           file=os.path.relpath(USER_SUITE, SUITE_DIR))
    finish(t, body)
    return t["id"]


# ---------------------------------------------------------------- routing
def get(path, query):
    q = {k: v[0] for k, v in query.items()}
    if path == "/api/engine/info":
        return info()
    if path == "/api/engine/games":
        return list_games(q.get("src"))
    if path == "/api/engine/game":
        gs = load_games(q.get("src"))
        i = num(q.get("i"), 0, len(gs) - 1, "game")
        g = gs[i]
        return game_obj(g["fen"], g["moves"], label=g["label"], result=g["result"], event=g["event"])
    if path == "/api/engine/task":
        return task_view(q.get("id"))
    if path == "/api/engine/suites":
        return suite_files()
    if path == "/api/engine/suite":
        return suite_view(q.get("file"))
    return None


def post(path, f):
    if path == "/api/engine/parse":
        return parse_text(f.get("text"))
    if path == "/api/engine/replay":
        return game_obj(f.get("fen") or START, f.get("moves") or [])
    if path == "/api/engine/analyze":
        return analyze(f)
    if path == "/api/engine/netmove":
        return net_move(f)
    if path == "/api/engine/search":
        return dict(id=start_search(f))
    if path == "/api/engine/perft":
        return dict(id=start_perft(f))
    if path == "/api/engine/game":
        return dict(id=start_game(f))
    if path == "/api/engine/suite_add":
        return dict(id=suite_add(f))
    if path == "/api/engine/stop":
        return dict(message=stop(f.get("id")))
    return None
