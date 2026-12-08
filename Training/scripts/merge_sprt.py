#!/usr/bin/env python3
"""Merge the change of a passed SPRT (H1) into the engine and commit it (no manual steps).

    merge_sprt.py JOB_ID [--dry-run] [--same-engine]

--same-engine: the defaults files were committed after the SPRT without a change (refactor);
checked: the SPRT's engine copy must be byte-identical to the current MainEngine-avx512 build.

The change is read from the SPRT's engine-1 options (engine 2 = the defaults):
  NAME=VALUE        a search parameter / switch: new default in types.h
                    (POLICY_SCALE_X100 also sets POLICY_SCALE)
  policy_file=NET   embed a new policy net: permutation (compute_permutation.py),
  value_file=NET    NetPack .dhn, INCBIN lines in main.cpp and CheckerBoard.cpp
Then: rebuild MainEngine, -vnni, -avx512; every bench must equal the bench of the
OLD engine run with the SPRT's options (the change is embedded exactly as tested);
the bench reference is updated and one git commit is made (no push).
Anything unexpected aborts before the commit and restores the files.

Requirements: the SPRT result is H1; no uncommitted changes in the engine sources and
net files; the current build matches the expected bench.
"""
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dh_catalog as cat  # noqa: E402

ROOT = "/home/leaguerobin/DarkHorse"
TRAIN = os.path.join(ROOT, "Training")
SRC = os.path.join(ROOT, "Checkers", "CheckerEngineX")
BUILD = os.path.join(ROOT, "cmake-build-debug")
PY = os.path.expanduser("~/training/bin/python")
TYPES = os.path.join(SRC, "types.h")
INCBIN_FILES = [os.path.join(SRC, "main.cpp"), os.path.join(SRC, "CheckerBoard.cpp")]
BUILDS = ["MainEngine-avx512", "MainEngine-vnni", "MainEngine"]
MERGED = os.path.join(TRAIN, "merged_sprts.json")  # log path -> commit
NETS = {  # option -> (INCBIN symbol, L1, NetPack layout, positions for the permutation)
    "policy_file": ("policy", 1024, "1024 32 32 128 128",
                    os.path.join(ROOT, "TrainingData", "new.val.children.samples")),
    "value_file": ("network", 2048, "2048 32 32 1 128", "/mnt/c/TrainingData/evallog/search20ms.samples"),
}


class Abort(Exception):
    pass


PARAMS_H = os.path.join(SRC, "Params.h")


def param_var(name):
    """tuning name -> C++ variable (Params.h table, e.g. PROBCUT_MARGIN -> prob_cut)"""
    m = re.fullmatch(r"LMP_TAIL_(\d)", name)
    if m:  # one tail per depth, defaults in the array literal LMP_TAIL_DEFAULT (types.h)
        return f"LMP_TAIL_DEFAULT[{m.group(1)}]"
    m = re.search(rf'\{{"{re.escape(name)}",\s*&(\w+),', open(PARAMS_H).read())
    if not m:
        raise Abort(f"{name}: not a tunable parameter (not in Params.h)")
    return m.group(1)


def sync_derived(src):
    """everything apply_params() derives, written as literals in types.h (the CheckerBoard DLL
    does not call apply_params, so these initialisers must match the parameter defaults)"""
    v = lambda name: int(src[slice(*decl_value(src, name))])
    src, n = re.subn(r"(LMR_TABLE_2D = compute_lmr_table\()-?\d+, -?\d+, -?\d+(\))",
                     rf"\g<1>{v('LMR_BASE_X100')}, {v('LMR_FACTOR_X100')}, {v('LMR_TABLE_MAX_FP')}\g<2>", src)
    if n != 1:
        raise Abort("LMR_TABLE_2D initialiser not found exactly once")
    src, n = re.subn(r"^(inline\s+float\s+POLICY_SCALE\s*=\s*)[\d.]+f", rf"\g<1>{v('POLICY_SCALE_X100') / 100:g}f",
                     src, count=1, flags=re.M)
    if n != 1:
        raise Abort("POLICY_SCALE initialiser not found")
    return src


def decl_value(src, var):
    """(start, end) of the default value of `var` in an `inline int` declaration of types.h
    (also inside `inline int A = 1, B = 2;`); exactly one is required"""
    m = re.fullmatch(r"(\w+)\[(\d+)\]", var)
    if m:  # element of a constexpr default array, e.g. LMP_TAIL_DEFAULT[3]
        code = re.sub(r"//[^\n]*|/\*.*?\*/", lambda c: " " * len(c.group()), src, flags=re.S)
        arr = list(re.finditer(rf"inline constexpr std::array<int,\s*\w+>\s+{re.escape(m.group(1))}\s*=\s*\{{([^}}]*)\}}", code))
        if len(arr) != 1:
            raise Abort(f"{m.group(1)}: {len(arr)} array declarations in types.h (need exactly one)")
        els = list(re.finditer(r"-?\d+", arr[0].group(1)))
        i = int(m.group(2))
        if i >= len(els):
            raise Abort(f"{var}: the array has {len(els)} elements")
        off = arr[0].start(1)
        return (off + els[i].start(), off + els[i].end())
    hits = []
    code = re.sub(r"//[^\n]*|/\*.*?\*/", lambda c: " " * len(c.group()), src, flags=re.S)  # comments blanked, offsets kept
    for m in re.finditer(rf"\b{re.escape(var)}\s*=\s*(-?\d+)(?=\s*[;,])", code):
        stmt = code[max(code.rfind(";", 0, m.start()), code.rfind("}", 0, m.start()), code.rfind("{", 0, m.start())) + 1:m.start()].strip()
        if stmt.startswith("inline int"):
            hits.append((m.start(1), m.end(1)))
    if len(hits) != 1:
        raise Abort(f"{var}: {len(hits)} 'inline int' declarations in types.h (need exactly one)")
    return hits[0]


def say(*a):
    print(*a, flush=True)


def run(cmd, cwd=ROOT, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, shell=isinstance(cmd, str))
    if check and r.returncode != 0:
        raise Abort(f"command failed: {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n{(r.stdout + r.stderr)[-1500:]}")
    return r.stdout


def find_job(jid):
    for p in (os.path.join(TRAIN, "job_queue.json"), os.path.join(TRAIN, "job_history.json")):
        try:
            for j in json.load(open(p)):
                if j.get("id") == jid:
                    return j
        except (OSError, ValueError):
            pass
    raise Abort(f"SPRT {jid} not found")


def tails_per_depth(o):
    """options of an engine from before 2026-12-07 evening, where LMP_TAIL_6 covered depths 6-8: a tuning
    result there has LMP_TAIL_1..6 and no LMP_TAIL_7; the current engine needs LMP_TAIL_7 = LMP_TAIL_8 = 6.
    (A test of single tails on the current engine never lists all six.)"""
    if all(f"LMP_TAIL_{i}" in o for i in range(1, 7)) and "LMP_TAIL_7" not in o:
        o["LMP_TAIL_7"] = o["LMP_TAIL_8"] = o["LMP_TAIL_6"]
    if "FH_BLEND_K" in o:
        raise Abort("FH_BLEND_K: an option of an older engine (now FH_BLEND_K_X4 = 4x): merge by hand")
    return o


def parse_opts(lst):
    out = {}
    for o in lst or []:
        if "=" not in o:
            raise Abort(f"cannot interpret engine option '{o}'")
        k, v = o.split("=", 1)
        if k in ("policy_perm", "value_perm", "mlh_perm"):
            continue   # the merge computes the permutation itself; a permutation never changes the bench
        out[k] = v
    return out


def bench(exe, opts=()):
    out = run([exe, "--bench", *opts], cwd=BUILD)
    m = re.search(r"bench nodes (\d+)", out)
    if not m:
        raise Abort(f"no bench result from {exe}")
    return int(m.group(1))


def defaults_changed_at():
    """time of the last commit that changed the engine defaults (types.h, INCBIN lines, nets)"""
    out = run(["git", "log", "-1", "--format=%ct", "--", "Checkers/CheckerEngineX/types.h",
               "Checkers/CheckerEngineX/main.cpp", "Checkers/CheckerEngineX/CheckerBoard.cpp", "*.dhn", "*.perm"]).strip()
    return float(out) if out else 0.0


def plan(opts1, opts2, ended=None, changed_at=None):
    """what a merge would change, without building: dict(state, changes, reason)
    state: "mergeable" | "defaults" (nothing to change) | "manual" (cannot be merged here)"""
    o1, o2 = dict(o.split("=", 1) for o in opts1 or [] if "=" in o), dict(o.split("=", 1) for o in opts2 or [] if "=" in o)
    if len(o1) != len(opts1 or []) or len(o2) != len(opts2 or []):
        return dict(state="manual", changes=[], reason="an engine option is not of the form name=value")
    for o in (o1, o2):   # permutations: computed by the merge itself (parse_opts drops them too)
        for k in ("policy_perm", "value_perm", "mlh_perm"):
            o.pop(k, None)
    try:
        o1 = tails_per_depth(o1)
    except Abort as e:
        return dict(state="manual", changes=[], reason=str(e))
    if o1.get("nodes") is not None and o1.get("nodes") == o2.get("nodes"):
        o1.pop("nodes"), o2.pop("nodes")
    if o2:
        return dict(state="manual", changes=[], reason=f"engine 2 had options ({', '.join(o2)}): not a test against the defaults")
    if not o1:
        return dict(state="manual", changes=[], reason="no engine options: the tested change is in the code")
    types = open(TYPES).read()
    incbin = open(INCBIN_FILES[0]).read()
    changes = []
    for k, v in o1.items():
        if k in NETS:
            sym = NETS[k][0]
            base = os.path.basename(v)[:-len(".quant")] if v.endswith(".quant") else None
            if not base:
                return dict(state="manual", changes=[], reason=f"{k}: not a .quant file")
            arch = cat.quant_arch(v) if os.path.exists(v) else None
            if arch and arch[2] != 128:
                return dict(state="manual", changes=[], reason=f"{k}: a {arch[2]}-bucket net, the engine embeds 128-bucket nets")
            cur = re.search(rf'^INCBIN\({sym},\s*"([^"]+)\.dhn"\)', incbin, re.M)
            if not cur or cur.group(1) != base:
                if not os.path.exists(v):
                    return dict(state="manual", changes=[], reason=f"{k}: {v} no longer exists")
                changes.append(dict(name=f"{'policy' if sym == 'policy' else 'value'} net", old=cur.group(1) if cur else "?", new=base))
            continue
        if not re.fullmatch(r"-?\d+", v):
            return dict(state="manual", changes=[], reason=f"{k}={v}: not an integer parameter")
        try:
            a, b = decl_value(types, param_var(k))
        except Abort as e:
            return dict(state="manual", changes=[], reason=str(e))
        if int(types[a:b]) != int(v):
            changes.append(dict(name=k, old=int(types[a:b]), new=int(v)))
    if not changes:
        return dict(state="defaults", changes=[], reason="all tested values are already the defaults")
    # an H1 holds against the defaults of its time: after a later change of the defaults the
    # merge would undo newer results
    changed_at = defaults_changed_at() if changed_at is None else changed_at
    if ended and ended < changed_at:
        return dict(state="outdated", changes=changes,
                    reason="the engine defaults changed after this SPRT (it was tested against older defaults); "
                           "re-run the SPRT against the current engine to merge it")
    return dict(state="mergeable", changes=changes, reason="")


def main():
    jid = sys.argv[1]
    dry = "--dry-run" in sys.argv
    j = json.load(open(jid)) if jid.endswith(".json") else find_job(jid)  # a .json file: tests
    if j.get("kind") != "sprt" or j.get("result") != "H1":
        raise Abort(f"{j.get('name')}: only a passed SPRT (H1) can be merged (result: {j.get('result')})")
    o1, o2 = tails_per_depth(parse_opts(j.get("opts1"))), parse_opts(j.get("opts2"))
    for k in ("nodes",):  # node-limited SPRTs give both engines the node budget
        if o1.get(k) == o2.get(k):
            o1.pop(k, None)
            o2.pop(k, None)
    if o2:
        raise Abort(f"engine 2 had options {o2}: the merge needs engine 2 = the defaults")
    if not o1:
        raise Abort("engine 1 had no options: the change was in the code; merge it by hand")
    say(f"SPRT {j['name']}: H1, engine-1 options {o1}")

    changed_at = None
    if "--same-engine" in sys.argv:
        # a commit after the SPRT touched the default files without changing them (e.g. a refactor):
        # allowed only if the SPRT's engine copy is byte-identical to the current build
        eng = os.path.join(TRAIN, "Engines", j.get("engine", ""))
        cur = os.path.join(BUILD, "MainEngine-avx512")
        if not (os.path.isfile(eng) and open(eng, "rb").read() == open(cur, "rb").read()):
            raise Abort("--same-engine: the SPRT's engine copy differs from the current MainEngine-avx512 build")
        say("--same-engine: the SPRT's engine copy is byte-identical to the current build")
        changed_at = 0.0
    p = plan(j.get("opts1"), j.get("opts2"), j.get("ended"), changed_at)
    if p["state"] != "mergeable":
        raise Abort(p["reason"])

    # clean state: committed sources and nets, current build = expected bench
    dirty = run(["git", "status", "--porcelain", "--untracked-files=no", "--", "Checkers/CheckerEngineX", "*.dhn", "*.perm", "*.quant"]).strip()
    if dirty:
        raise Abort("uncommitted changes in the engine sources or net files:\n" + dirty)
    exe = os.path.join(BUILD, BUILDS[0])
    exp_old = cat.bench_expected()
    b_old = bench(exe)
    if b_old != exp_old:
        raise Abort(f"the current build gives bench {b_old}, expected {exp_old}: run Build & bench first")

    # the target: the old engine with the tested options
    flags = []
    for k, v in o1.items():
        flags += [f"--{k}", v]
    b_new = bench(exe, flags)
    say(f"bench with the SPRT options: {b_new} (now {b_old})")

    types = open(TYPES).read()
    if sync_derived(types) != types:
        raise Abort("types.h: LMP_MASS / LMR_TABLE_2D / POLICY_SCALE initialisers do not match the parameter "
                    "defaults (fix by hand first)")
    params = {}
    nets = {}
    for k, v in o1.items():
        if k in NETS:
            if not v.endswith(".quant") or not os.path.exists(v):
                raise Abort(f"{k}: {v} is not an existing .quant file")
            nets[k] = v
        else:
            if not re.fullmatch(r"-?\d+", v):
                raise Abort(f"{k}={v}: only integer parameters can be merged")
            decl_value(types, param_var(k))  # checks that the declaration is found
            params[k] = int(v)

    for k in [k for k, v in params.items() if int(types[slice(*decl_value(types, param_var(k)))]) == v]:
        params.pop(k)  # already the default
    if not params and not nets:
        raise Abort("nothing to merge: the tested values are already the defaults")
    changed, added, desc, created = [], [], [], []
    backup = {p: open(p).read() for p in [TYPES] + INCBIN_FILES}
    try:
        # parameters / switches
        for k, v in params.items():
            a, b = decl_value(types, param_var(k))
            old = types[a:b]
            types = types[:a] + str(v) + types[b:]
            desc.append(f"{k} {old} -> {v}")
        types = sync_derived(types)
        if params:
            open(TYPES, "w").write(types)
            changed.append(TYPES)

        # nets
        for k, path in nets.items():
            sym, l1, layout, positions = NETS[k]
            base = os.path.basename(path)[:-len(".quant")]
            quant, perm, dhn = (os.path.join(ROOT, base + e) for e in (".quant", ".perm", ".dhn"))
            created += [f for f in (quant, perm, dhn) if not os.path.exists(f)]
            if os.path.realpath(path) != os.path.realpath(quant):
                shutil.copy2(path, quant)
            say(f"{k}: permutation for {base} (L1 {l1}) ...")
            run([PY, os.path.join(TRAIN, "scripts", "compute_permutation.py"), "--net", quant, "--l1", str(l1),
                 "--positions", positions, "--out", perm], cwd=TRAIN)
            say(f"{k}: NetPack ...")
            run([os.path.join(BUILD, "NetPack"), "pack", quant, *layout.split(), dhn])
            for f in INCBIN_FILES:
                s = open(f).read()
                s2, n1 = re.subn(rf'^INCBIN\({sym},\s*"[^"]+"\)', f'INCBIN({sym}, "{base}.dhn")', s, flags=re.M)
                s2, n2 = re.subn(rf'^INCBIN\({sym}_perm,\s*"[^"]+"\)', f'INCBIN({sym}_perm, "{base}.perm")', s2, flags=re.M)
                if n1 != 1 or n2 != 1:
                    raise Abort(f"{os.path.basename(f)}: INCBIN({sym}...) lines not found exactly once")
                open(f, "w").write(s2)
                if f not in changed:
                    changed.append(f)
            added += [quant, perm, dhn]
            desc.append(f"{'policy' if sym == 'policy' else 'value'} net {base}")

        # build and check: every build must give the bench of the tested configuration
        say("building ...")
        run(["cmake", "--build", ".", "--target", *BUILDS, "-j", "8"])
        log = ["BUILD OK"]
        for b in BUILDS:
            v = bench(os.path.join(BUILD, b))
            log += [f"== bench {b}", f"bench nodes {v}"]
            say(f"bench {b}: {v}")
            if v != b_new:
                raise Abort(f"{b}: bench {v} differs from the tested configuration {b_new}")
        if dry:
            raise Abort("dry run: everything checked, nothing committed")

        # bench reference, build status, commit
        open(cat.BENCH_EXPECTED, "w").write(str(b_new))
        cat.store_build(dict(git=None, log=None), "\n".join(log))
        fin = j.get("final") or {}
        tc = f"{j['nodes']} nodes" if j.get("mode") == "nodes" else f"{j.get('time')} ms"
        title = ", ".join(desc)
        body = (f"SPRT {j['name']}: H1"
                + (f" {fin['elo']:+.1f} +- {fin['err']:.1f}, {fin.get('games', 0)} games" if fin.get("elo") is not None else "")
                + f", {tc}, [{j.get('elo0')}, {j.get('elo1')}], book {os.path.basename(str(j.get('book', '')))}."
                + f"\nBench {b_new}.")
        rel = [os.path.relpath(p, ROOT) for p in changed]
        run(["git", "add", "--", *rel])
        if added:
            run(["git", "add", "-f", "--", *[os.path.relpath(p, ROOT) for p in added]])
        run(["git", "commit", "-q", "-m", title + "\n\n" + body])
        h = run(["git", "log", "--oneline", "-1"]).strip()
        say(f"MERGED: {h}")
        rec = cat.read_json(MERGED, {})
        rec[j.get("log") or j.get("name")] = dict(commit=h.split()[0], when=__import__("time").time(), change=title)
        cat.write_json(MERGED, rec)
    except Abort:
        # restore the sources; the build is redone so the binaries match again
        for p, s in backup.items():
            open(p, "w").write(s)
        for p in created:  # only files this run created
            try:
                os.remove(p)
            except OSError:
                pass
        if changed or added:
            say("restored the sources, rebuilding the previous state ...")
            run(["cmake", "--build", ".", "--target", *BUILDS, "-j", "8"], check=False)
        raise


if __name__ == "__main__":
    try:
        main()
    except Abort as e:
        print(f"NOT MERGED: {e}", flush=True)
        sys.exit(1)
