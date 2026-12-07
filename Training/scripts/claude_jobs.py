#!/usr/bin/env python3
"""Claude Code (headless, `claude -p`) for two jobs of the control page; started only by a
button, with the owner's own Claude login, never automatically.

  explain   read-only: why did a job fail (log + code); answer streamed to the page
  remove    an H0 SPRT of search switches: remove the switches completely (project rule
            "H0 -> remove completely"); Claude edits, builds and benches, never commits.
            The server then checks the bench itself and the owner commits or discards
            the diff on the page.

    claude_jobs.py remove SPEC.json      (run by the job queue, tools lane)

Events of a run (text, tool calls, result) go to EVENTS (jsonl) for the page.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dh_catalog as cat  # noqa: E402

ROOT = os.environ.get("DH_ROOT", "/home/leaguerobin/DarkHorse")   # DH_ROOT: e.g. a rented GPU machine
TRAIN = os.path.join(ROOT, "Training")
TYPES = os.path.join(ROOT, "Checkers", "CheckerEngineX", "types.h")
BUILD = os.path.join(ROOT, "cmake-build-debug")
LOGS = os.path.join(TRAIN, "tool_logs")
BUILDS = ["MainEngine-avx512", "MainEngine-vnni", "MainEngine"]
CLAUDE = os.path.expanduser("~/.local/bin/claude")

READ_ONLY = ["Read", "Grep", "Glob", "Bash(tail:*)", "Bash(head:*)", "Bash(grep:*)", "Bash(wc:*)", "Bash(ls:*)", "Bash(stat:*)",
             "Bash(git log:*)", "Bash(git diff:*)", "Bash(git show:*)", "Bash(git status:*)"]
EDITING = READ_ONLY + ["Edit", "MultiEdit", "Bash(cmake --build:*)", "Bash(cmake-build-debug/MainEngine:*)",
                       "Bash(cmake-build-debug/MainEngine-avx512:*)", "Bash(./cmake-build-debug/MainEngine:*)"]
NEVER = ["Bash(git commit:*)", "Bash(git push:*)", "Bash(git checkout:*)", "Bash(git reset:*)",
         "Bash(git stash:*)", "Bash(rm:*)", "Write", "WebFetch", "WebSearch"]


# ---------------------------------------------------------------- running claude
def events_path(tid):
    return os.path.join(LOGS, f"claude_{tid}.jsonl")


def run_claude(tid, prompt, allowed, state, model=None, effort=None):
    """runs `claude -p` and appends simplified events to events_path(tid); `state` (dict) gets
    proc / result / cost / error; returns the final text. model / effort: None = the defaults"""
    os.makedirs(LOGS, exist_ok=True)
    out = open(events_path(tid), "a")

    def ev(**e):
        e["t"] = time.time()
        out.write(json.dumps(e) + "\n")
        out.flush()

    cmd = [CLAUDE, "-p", prompt, "--output-format", "stream-json", "--verbose", "--no-session-persistence",
           "--strict-mcp-config", "--allowedTools", *allowed, "--disallowedTools", *NEVER]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    state["proc"] = p
    final = ""
    for line in p.stdout:
        try:
            e = json.loads(line)
        except ValueError:
            if line.strip():
                ev(kind="note", text=line.strip()[:300])
            continue
        t = e.get("type")
        if t == "assistant":
            for b in e["message"].get("content", []):
                if b.get("type") == "text" and b.get("text", "").strip():
                    ev(kind="text", text=b["text"])
                elif b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    what = inp.get("file_path") or inp.get("pattern") or inp.get("command") or ""
                    ev(kind="tool", text=f"{b.get('name')} {str(what)[:160]}")
        elif t == "result":
            final = e.get("result") or ""
            state.update(cost=e.get("total_cost_usd"), turns=e.get("num_turns"),
                         denied=len(e.get("permission_denials") or []))
            ev(kind="result", text=final, error=bool(e.get("is_error")), turns=e.get("num_turns"))
    p.wait()
    state["proc"] = None
    out.close()
    return final


# ---------------------------------------------------------------- explain (read-only)
TASKS = {}
EXPLAINED = os.path.join(LOGS, "claude_explained.json")  # job id -> task id of its last analysis

FORMAT = """Format the answer in Markdown for a small window:
- start directly with the content (no greeting, no preamble, no restating the question);
- use `## ` headings only if the answer has more than one part, never deeper than `### `;
- numbered lists for steps or ranked causes, short bullet points otherwise;
- file references as `path:line` in backticks, short log excerpts in fenced code blocks;
- keep it brief: a few short sections at most."""


def explain(job, fresh=False):
    """read-only analysis of a finished job; returns (task id, cached?). One analysis per job
    is kept (on disk): unless `fresh`, a second request returns the existing one"""
    known = cat.read_json(EXPLAINED, {})
    old = known.get(job.get("id"))
    if old and not fresh and (old in TASKS or os.path.exists(events_path(old))):
        return old, True
    tid = f"x{int(time.time() * 1000)}"
    known[job.get("id")] = tid
    cat.write_json(EXPLAINED, known)
    log = job.get("log") or ""
    try:
        tail = "".join(open(log, errors="ignore").readlines()[-80:]) if log else ""
    except OSError:
        tail = "(log not readable)"
    info = {k: v for k, v in job.items() if k not in ("cmd",) and not isinstance(v, (list, dict)) or k in ("opts1", "opts2")}
    prompt = f"""A job of the DarkHorse control page (Training/scripts/control_server.py) ended badly.
Find out why. Read the log and, where needed, the code that produced it. Do not change any file.

Job: {json.dumps(info, default=str)[:3000]}
Log file: {log}
Last lines of the log:
---
{tail[-6000:]}
---

Answer for the owner, short and concrete, in two parts:
1. Cause (one or two sentences), with the evidence (log line / file:line).
2. What to do about it (or that nothing needs to be done).
Say clearly if you are not sure.

""" + FORMAT
    state = TASKS[tid] = dict(id=tid, kind="explain", job=job.get("name"), state="running", started=time.time())

    def body():
        try:
            run_claude(tid, prompt, READ_ONLY, state)
            state["state"] = "done"
        except Exception as e:  # noqa
            state.update(state="error", error=str(e))
        state["ended"] = time.time()
    threading.Thread(target=body, daemon=True).start()
    return tid, False


PURPOSED = os.path.join(LOGS, "claude_purpose.json")   # job id -> task id of its purpose note
PURPOSE_MODEL, PURPOSE_EFFORT = "sonnet", "low"         # "why is this job here": cheap and quick


def purpose(job, queue=(), fresh=False):
    """read-only: why is this job in the queue (idea, what is tested, what the result decides);
    one answer per job is kept on disk, unless `fresh` a second request returns it"""
    known = cat.read_json(PURPOSED, {})
    old = known.get(job.get("id"))
    if old and not fresh and (old in TASKS or os.path.exists(events_path(old))):
        return old, True
    tid = f"p{int(time.time() * 1000)}"
    known[job.get("id")] = tid
    cat.write_json(PURPOSED, known)
    skip = ("cmd", "log_tail", "history", "argv")
    info = {k: v for k, v in job.items() if k not in skip}
    others = [f"{j.get('kind')} {j.get('name')} ({j.get('state')}{', ' + str(j.get('result')) if j.get('result') else ''})"
              for j in queue if j.get("id") != job.get("id")][-40:]
    prompt = f"""A job in the queue of the DarkHorse control page (Training/scripts/control_server.py).
Explain to the owner WHY it is there: the idea behind it, what exactly it tests, and what its
result will decide. Do not change any file.

Sources (read what is needed, briefly): Training/notes/project_context.md and
Training/notes/session_notes.md (decisions and history), the SPRT/training logs it refers to,
`git log --oneline -30`, and the other jobs in the queue (jobs of one experiment usually come
as a series: compare their settings to see what differs).

Job: {json.dumps(info, default=str)[:4000]}
Other jobs in the queue (oldest first): {json.dumps(others)[:3000]}

Answer in at most ~150 words, three short parts:
**Idea** (why this experiment / change), **What is tested** (the setup: what differs from the
baseline, which baseline), **What the result decides** (what happens on success / failure).
If the notes and logs do not state the reason, say so and mark the answer as inferred from the
settings.

""" + FORMAT
    state = TASKS[tid] = dict(id=tid, kind="purpose", job=job.get("name"), state="running", started=time.time())

    def body():
        try:
            # a short summary from notes and settings: the cheaper model at low effort is enough
            run_claude(tid, prompt, READ_ONLY, state, model=PURPOSE_MODEL, effort=PURPOSE_EFFORT)
            state["state"] = "done"
        except Exception as e:  # noqa
            state.update(state="error", error=str(e))
        state["ended"] = time.time()
    threading.Thread(target=body, daemon=True).start()
    return tid, False


def purposed_jobs():
    return cat.read_json(PURPOSED, {})


PARAM_NOTES = os.path.join(LOGS, "claude_param_notes.json")   # parameter name -> one sentence
_param_task = {}


def param_notes():
    """{name: sentence} and whether an explanation run is going on"""
    return cat.read_json(PARAM_NOTES, {}), bool(_param_task.get("running"))


def explain_params(params, fresh=False):
    """one Claude run (Sonnet, low effort, read-only) explains the tuning parameters in one short
    sentence each; only the ones without a stored sentence unless `fresh`. Returns the count asked."""
    known = {} if fresh else cat.read_json(PARAM_NOTES, {})
    todo = [p for p in params if p["name"] not in known]
    if _param_task.get("running"):
        return -1          # a run is going on already
    if not todo:
        return 0
    lst = "\n".join(f"{p['name']} (default {p['default']}, range {p['min']}..{p['max']})" for p in todo)
    prompt = f"""Explain the tunable search parameters of the DarkHorse checkers engine for the tuning page.
Look them up in Checkers/CheckerEngineX/Params.h, types.h and where they are used (grep). Do not
change any file. For EACH parameter write ONE short sentence (at most ~20 words, plain English)
saying what it controls in the search and in which direction a larger value acts (e.g. "larger =
prunes less"). Suffixes: _X4 / _X8 / _X16 / _X100 = value scaled by 4 / 8 / 16 / 100, _FP = fixed point / 1024.

Parameters:
{lst}

Answer with ONLY a JSON object {{"NAME": "sentence", ...}} covering every parameter above, no other text."""
    tid = f"q{int(time.time() * 1000)}"
    state = TASKS[tid] = dict(id=tid, kind="params", state="running", started=time.time())
    _param_task.update(running=True, tid=tid)

    def body():
        try:
            out = run_claude(tid, prompt, READ_ONLY, state, model=PURPOSE_MODEL, effort=PURPOSE_EFFORT)
            txt = out.strip()
            txt = txt[txt.find("{"): txt.rfind("}") + 1]
            notes = json.loads(txt)
            cur = {} if fresh else cat.read_json(PARAM_NOTES, {})
            cur.update({k: str(v).strip() for k, v in notes.items() if isinstance(v, str)})
            cat.write_json(PARAM_NOTES, cur)
            state["state"] = "done"
        except Exception as e:  # noqa
            state.update(state="error", error=str(e))
        finally:
            _param_task["running"] = False
            state["ended"] = time.time()
    threading.Thread(target=body, daemon=True).start()
    return len(todo)


def task_view(tid):
    st = TASKS.get(tid) or dict(id=tid)  # after a server restart: from the events file
    evs = []
    try:
        evs = [json.loads(l) for l in open(events_path(tid)) if l.strip()]
    except OSError:
        pass
    if "state" not in st:
        st = dict(st, state="done" if any(e.get("kind") == "result" for e in evs) else "stopped")
    return dict({k: v for k, v in st.items() if k != "proc"}, events=evs)


def explained_jobs():
    return cat.read_json(EXPLAINED, {})


def stop(tid):
    p = TASKS.get(tid, {}).get("proc")
    if p and p.poll() is None:
        p.terminate()


# ---------------------------------------------------------------- remove H0 switches
def switches():
    """name -> default of the 'search switches under test' block in types.h"""
    src = open(TYPES).read()
    i = src.find("// search switches under test")
    if i < 0:
        return {}
    block = src[i:]
    end = re.search(r"\n\s*\n", block)
    block = block[:end.start()] if end else block
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"inline int (\w+) = (-?\d+);", block)}


def remove_plan(opts1, opts2):
    """for an H0 SPRT: which switches a removal concerns, or why there is none"""
    common = set(opts1 or []) & set(opts2 or [])
    tested = [o for o in opts1 or [] if o not in common and not o.startswith("nodes=")]
    if not tested:
        return dict(state="none", names=[], reason="no tested engine options (a code change)")
    sw = switches()
    names = [o.split("=", 1)[0] for o in tested]
    if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", n) for n in names):  # nets and other engine options
        return dict(state="none", names=names, reason="a net or engine-option test: no code to remove")
    unknown = [n for n in names if n not in sw]
    if unknown:
        gone = [n for n in unknown if not re.search(rf"\b{n}\b", open(TYPES).read())]
        if gone and len(gone) == len(unknown):
            return dict(state="removed", names=names, reason="already removed from the code")
        return dict(state="none", names=names, reason=f"not a switch under test: {', '.join(unknown)} (a tuning parameter value)")
    return dict(state="removable", names=names, baseline=sorted(common), reason="")


def remove_prompt(spec, bench):
    names = ", ".join(spec["names"])
    base = f" Both engines also had {', '.join(spec['baseline'])} (that is the current default, keep it)." if spec.get("baseline") else ""
    return f"""The SPRT "{spec['name']}" tested the search switch(es) {names} (engine-1 options:
{' '.join(spec['opts1'])}) against the defaults and failed (H0).{base}
Project rule (Training/notes/project_context.md): a feature with H0 is removed completely.

Remove {names} completely from the engine:
- the variable(s) in Checkers/CheckerEngineX/types.h and their entries in Params.h,
- every code path that only runs when the switch is not at its default (keep the default path),
- helpers, comments and help-text lines that only exist for these switches,
- mentions in the SPSA / SPRT scripts under Training/ if a switch is listed there.
Do not touch other switches, the notes, or anything unrelated.

The default behaviour must not change: build with
  cmake --build . --target MainEngine MainEngine-avx512 -j 8
and check that `cmake-build-debug/MainEngine-avx512 --bench` still prints bench nodes {bench}.
Do NOT commit, stash, reset or check out anything; the owner reviews the diff.
Finish with a short summary of what you removed: Markdown bullet points ("- "), one per file,
no headings, no preamble."""


ENGINE_PATHS = ["Checkers", "CMakeLists.txt"]   # what a removal may change


def _diff_outside():
    """{file: hash of its diff} for uncommitted changes outside the engine sources"""
    import hashlib
    files = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    out = {}
    for f in files:
        if any(f == p or f.startswith(p + "/") for p in ENGINE_PATHS):
            continue
        d = subprocess.run(["git", "diff", "HEAD", "--", f], cwd=ROOT, capture_output=True).stdout
        out[f] = hashlib.sha1(d).hexdigest()
    return out


def remove_job(spec_path):
    spec = json.load(open(spec_path))
    tid = spec["tid"]
    review = spec_path.replace(".json", ".review.json")
    bench_ref = cat.bench_expected()
    # the removal changes engine code only: other uncommitted work (page, scripts) may stay,
    # uncommitted engine changes would end up in the review diff
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--"] + ENGINE_PATHS, cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("FAILED: uncommitted changes in the engine sources (the diff must contain only the removal):\n" + dirty, flush=True)
        sys.exit(1)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    outside_before = _diff_outside()
    print(f"claude: removing {', '.join(spec['names'])} (bench must stay {bench_ref})", flush=True)
    state = {}
    summary = run_claude(tid, remove_prompt(spec, bench_ref), EDITING, state)
    print(f"claude finished: {state.get('turns')} turns, {state.get('denied', 0)} denied tool calls", flush=True)
    # independent check: all builds, bench unchanged
    b = subprocess.run(["cmake", "--build", ".", "--target", *BUILDS, "-j", "8"], cwd=ROOT, capture_output=True, text=True)
    benches = {}
    if b.returncode == 0:
        for x in BUILDS:
            o = subprocess.run([os.path.join(BUILD, x), "--bench"], cwd=BUILD, capture_output=True, text=True).stdout
            m = re.search(r"bench nodes (\d+)", o)
            benches[x] = int(m.group(1)) if m else None
    diff = subprocess.run(["git", "diff", "--"] + ENGINE_PATHS, cwd=ROOT, capture_output=True, text=True).stdout
    stat = subprocess.run(["git", "diff", "--stat", "--"] + ENGINE_PATHS, cwd=ROOT, capture_output=True, text=True).stdout
    # anything Claude changed outside the engine is not part of the review: shown, and blocks the commit
    outside = sorted(f for f, h in _diff_outside().items() if outside_before.get(f) != h)
    if outside:
        stat += "\nALSO CHANGED OUTSIDE THE ENGINE (not in this review, check by hand): " + ", ".join(outside)
        summary = (summary or "") + "\n\n**Warning:** also changed outside the engine sources: " + ", ".join(outside)
    ok = (b.returncode == 0 and benches and all(v == bench_ref for v in benches.values()) and bool(diff.strip())
          and not outside)
    json.dump(dict(state="pending", head=head, names=spec["names"], sprt=spec["name"], sprt_log=spec.get("log"),
                   summary=summary, diff=diff[:400_000], stat=stat, build_ok=b.returncode == 0,
                   build_tail=(b.stdout + b.stderr)[-3000:] if b.returncode else "", benches=benches,
                   bench_ref=bench_ref, bench_ok=bool(ok), files=re.findall(r"^diff --git a/(\S+)", diff, re.M)),
              open(review, "w"))
    print(("REVIEW READY: bench unchanged in all builds" if ok else
           "REVIEW READY (WARNING): " + ("no changes" if not diff.strip() else "build failed" if b.returncode
                                         else f"bench {benches} != {bench_ref}")), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "remove":
        remove_job(sys.argv[2])
