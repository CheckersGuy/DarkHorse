#!/usr/bin/env python3
"""reh_page.py PORT HOST [OUT]: run AT HOME. Every 60 s reads the rehearsal's training log on the rented machine
and writes a static page with every validation (trained + EMA weights, % against the old 8 x 512's final values),
the speed, learning rate and chunk count. Default OUT = the control page's build folder, so the page is at
http://localhost:8765/rehearsal.html (the page reloads itself every 60 s). Runs until killed."""
import html, os, re, subprocess, sys, time

PORT, HOST = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "..", "..", "webui", "dist", "rehearsal.html")
SSH = ["ssh", "-i", os.path.expanduser("~/.ssh/vast_ed25519"), "-o", "BatchMode=yes", "-o", "LogLevel=ERROR",
       "-o", "ConnectTimeout=30", "-p", PORT, f"root@{HOST}"]
R = "/workspace/dh/DarkHorse/Training/exp_logs"
POS_PER_PASS, BATCH = 999_000_000, 2048
# old 8 x 512 (tf8x512_final, one pass over the 1B set): value new.val, regret, top-1, CE, 2.5k / 50k labels 10+, captures regret
REF = dict(v=0.00322, r=7.32, t=93.1, ce=1.2465, l25=0.00510, l50=0.00845, cr=3.15)
COLS = [("value new.val", "v", 6), ("regret", "r", 2), ("top-1 %", "t", 1), ("policy CE", "ce", 4),
        ("2.5k labels 10+", "l25", 6), ("50k labels 10+", "l50", 6), ("captures regret", "cr", 2)]


def fetch():
    cmd = (f"cat {R}/reh8x512.log; for f in {R}/reh8x512_b*.log {R}/reh8x512_dtest.log; do [ -f $f ] && echo '#### BRANCH '$f && cat $f; done; "
           "echo '#### CHUNKS'; ls /workspace/dh/DarkHorse/TrainingData/chunks/ | grep -c 'data.c.*dhz$'; "
           "echo '#### GPU'; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader")
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=120).stdout


def parse_runs(text):
    parts = re.split(r"^#### BRANCH (\S+)$", text, flags=re.M)
    runs = [("main", parts[0])]
    for i in range(1, len(parts) - 1, 2):
        runs.append((os.path.basename(parts[i]).replace(".log", ""), parts[i + 1]))
    return runs


def table_row(block_text, name, step, ema):
    h = f"validation on {name} after step {step}" + (" (EMA weights):" if ema else ":")
    i = block_text.find(h)
    if i < 0:
        return None
    for line in block_text[i:].split("\n")[1:6]:
        if line.strip().startswith("transformer"):
            return line.split()[1:]
    return None


def validations(log):
    out = []
    steps = [int(s) for s in re.findall(r"validation on the capture positions after step (\d+) \(EMA", log)]
    speed = [(int(a), int(b.replace(",", "")), c) for a, b, c in
             re.findall(r"^step (\d+)/\d+\s+([\d,]+) pos/s.*?lr ([\d.e+-]+)", log, re.M)]
    for st in steps:
        lr = next((c for a, b, c in reversed(speed) if a <= st), "")
        for ema in (False, True):
            n, a, b, c = (table_row(log, x, st, ema) for x in ("new.val", "2.5k labels", "50k labels", "the capture positions"))
            if not (n and a and b and c):
                continue
            out.append(dict(step=st, ema=ema, lr=lr, v=float(n[0]), ce=float(n[3]), r=float(n[4]), t=float(n[5]) * 100,
                            l25=float(a[2]), l50=float(b[2]), cr=float(c[4])))
    return out, speed


def cell(x, key, dec):
    ref = REF[key]
    d = (x / ref - 1) * 100
    better = d < 0 if key != "t" else d > 0
    cls = "good" if better else ""
    return f'<td>{x:.{dec}f}<br><span class="pct {cls}">{d:+.1f} %</span></td>'


def page(text):
    chunks = re.search(r"#### CHUNKS\n(\d+)", text)
    gpu = re.search(r"#### GPU\n(.+)", text)
    text = text.split("#### CHUNKS")[0]
    runs = parse_runs(text)
    body = []
    main_speed = None
    for name, log in runs:
        rows, speed = validations(log)
        if name == "main":
            main_speed = speed
        if not rows and name != "main":
            continue
        body.append(f"<h2>{html.escape(name if name != 'main' else 'main run (reh8x512)')}</h2>")
        body.append("<table><tr><th>step</th><th>passes</th><th>lr</th><th>weights</th>"
                    + "".join(f"<th>{c[0]}</th>" for c in COLS) + "</tr>")
        body.append("<tr class='ref'><td colspan=4>old 8 x 512, final (one pass over the 1B set)</td>"
                    + "".join(f"<td>{REF[k]}</td>" for _, k, _ in COLS) + "</tr>")
        for row in reversed(rows):
            cls = "ema" if row["ema"] else ""
            body.append(f"<tr class='{cls}'><td>{row['step']:,}</td><td>{row['step'] * BATCH / POS_PER_PASS:.3f}</td>"
                        f"<td>{row['lr']}</td><td>{'EMA' if row['ema'] else 'trained'}</td>"
                        + "".join(cell(row[k], k, d) for _, k, d in COLS) + "</tr>")
        body.append("</table>")
    info = []
    if main_speed:
        st, ps, lr = main_speed[-1]
        if len(main_speed) >= 2:
            (s0, p0, _), (s1, p1, _) = main_speed[-2], main_speed[-1]
            t0, t1 = s0 * BATCH / p0, s1 * BATCH / p1
            if t1 > t0:
                info.append(f"current speed {((s1 - s0) * BATCH / (t1 - t0)):,.0f} pos/s (last 2,000 steps, incl. validations)")
        info.append(f"step {st:,} = {st * BATCH / POS_PER_PASS:.3f} passes, lr {lr}")
    if chunks:
        info.append(f"chunks on the machine: {chunks.group(1)} of 100")
    if gpu:
        info.append(f"GPU use {html.escape(gpu.group(1).strip())}")
    errs = [l for l in text.split("\n") if re.search(r"Traceback|Error|Killed|out of memory", l)]
    if errs:
        info.append(f"<b class='bad'>log has {len(errs)} error line(s); last: {html.escape(errs[-1][:200])}</b>")
    now = time.strftime("%a %d.%m. %H:%M:%S")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>Rehearsal 8 x 512</title><style>
body{{font-family:system-ui,sans-serif;margin:20px;background:#fafafa;color:#222}}
table{{border-collapse:collapse;font-size:13px;margin-bottom:24px}}
th,td{{border:1px solid #ccc;padding:4px 8px;text-align:right}} th{{background:#eee;position:sticky;top:0}}
tr.ema td{{background:#f1f6ff}} tr.ref td{{background:#fff7d6;font-weight:600}}
.pct{{font-size:11px;color:#a33}} .pct.good{{color:#1a7f37;font-weight:600}} .bad{{color:#b00}}
.info{{margin:8px 0 16px;line-height:1.6}}</style></head><body>
<h1>Rehearsal 8 x 512 (relabelled chunks 1-100, 3 passes, WSD)</h1>
<div class="info">updated {now} (reloads every 60 s)<br>{'<br>'.join(info)}</div>
<p>% = difference to the old 8 x 512's final values (green = better). Validation every 2,400 steps; newest first.</p>
{''.join(body)}</body></html>"""


def data(text):
    """the same content as the page, as JSON for the design pages (rehearsal_a/b/c.html)"""
    import json
    chunks = re.search(r"#### CHUNKS\n(\d+)", text)
    gpu = re.search(r"#### GPU\n(.+)", text)
    body = text.split("#### CHUNKS")[0]
    runs = []
    status = {}
    for name, log in parse_runs(body):
        rows, speed = validations(log)
        for r in rows:
            r["passes"] = round(r["step"] * BATCH / POS_PER_PASS, 4)
        runs.append(dict(name="main run (reh8x512)" if name == "main" else name, rows=rows))
        if name == "main" and speed:
            st, ps, lr = speed[-1]
            status.update(step=st, passes=round(st * BATCH / POS_PER_PASS, 4), lr=lr)
            if len(speed) >= 2:
                (s0, p0, _), (s1, p1, _) = speed[-2], speed[-1]
                t0, t1 = s0 * BATCH / p0, s1 * BATCH / p1
                if t1 > t0:
                    status["speed"] = round((s1 - s0) * BATCH / (t1 - t0))
    status["chunks"] = int(chunks.group(1)) if chunks else None
    status["gpu"] = gpu.group(1).strip() if gpu else None
    # the main run waits for a chunk still being relabelled / pushed: its last reader line is a "waiting" line and
    # the GPU is idle (the reader also prints the line while it prepares the next chunk during training)
    main_log = parse_runs(body)[0][1]
    rl = re.findall(r"^chunks: (waiting for data\.c(\d+)|data\.c\d+ \()", main_log, flags=re.M)
    gp = re.match(r"(\d+)", status["gpu"] or "")
    status["waiting_for"] = int(rl[-1][1]) if rl and rl[-1][1] and gp and int(gp.group(1)) < 10 else None
    # errors since each run's latest (re)start: an error that a restart already got past stays out (it shows in
    # "restarts"); a run that crashes and does not come back keeps its error until it starts again
    errs, restarts = [], 0
    for name, log in parse_runs(body):
        parts = re.split(r"^resumed at step \d+$", log, flags=re.M)
        restarts += max(0, len(parts) - 2)
        errs += [f"{name}: {l}" for l in parts[-1].split("\n") if re.search(r"Traceback|Error|Killed|out of memory", l)]
    status["errors"] = len(errs)
    status["last_error"] = errs[-1][:200] if errs else ""
    status["restarts"] = restarts
    status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return json.dumps(dict(status=status, ref=REF, cols=[[c[0], c[1], c[2]] for c in COLS], runs=runs))


def write(path, content):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(content)
    os.replace(tmp, path)


SEEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "exp_logs", "rehearsal", "val_seen.json")


def timer(text, payload):
    """next-validation timer: the wall time each validation was first seen (polled every 20 s, kept in SEEN),
    the interval between validations seen one after the other, and the next validation's expected time"""
    import json
    seen = json.load(open(SEEN)) if os.path.exists(SEEN) else {}
    body = text.split("#### BRANCH")[0].split("#### CHUNKS")[0]
    steps = [int(x) for x in re.findall(r"validation on the capture positions after step (\d+) \(EMA", body)]
    now = time.time()
    for st in steps:
        seen.setdefault(str(st), now if st == steps[-1] else None)
    write(SEEN, json.dumps(seen))
    d = json.loads(payload)
    if steps:
        live = sorted((int(k), v) for k, v in seen.items() if v)
        gaps = [(b[1] - a[1]) / (b[0] - a[0]) * 2400 for a, b in zip(live, live[1:]) if b[0] - a[0] == 2400]
        sp = d["status"].get("speed")
        interval = sorted(gaps[-5:])[len(gaps[-5:]) // 2] if gaps else (2400 * BATCH / sp + 30 if sp else None)
        last = seen.get(str(steps[-1]))
        d["status"]["timer"] = dict(last_step=steps[-1], next_step=steps[-1] + 2400, last_at=last,
                                    interval=interval, measured=bool(gaps))
    return json.dumps(d)


PASS_STEPS = POS_PER_PASS // BATCH
BACKTEST_ERR = 0.03      # the saturating fit's error in the backtest (+-1..3 %): the range is at least this wide
FIT_FROM = 31_200        # first EMA validation after the warm-up (29,268 steps) used by the forecast


def forecast(payload):
    """estimate for the end of the current pass, EMA weights, before any decay. Every metric is fitted with a
    saturating power law y = a + b * step^-c (c by grid search, a and b by least squares) on all EMA validations
    of the main run after the warm-up (step >= FIT_FROM); top-1 as 100 - top-1. Chosen by a backtest on this run
    (2026-12-20: fitted up to steps 120k-160k, predicted step 259k): within about +-1..3 % on every metric, where
    the log-linear and plain power-law fits were 2..15 % too optimistic. Range = 10th..90th percentile of 200
    residual-bootstrap refits, at least +-BACKTEST_ERR (the noise alone gives a far too narrow range). Refitted every round, so it follows new validations."""
    import numpy as np
    main_run = next((r for r in payload["runs"] if r["name"].startswith("main")), None)
    if not main_run:
        return None
    rows = sorted((r for r in main_run["rows"] if r["ema"] and r["step"] >= FIT_FROM), key=lambda r: r["step"])
    if len(rows) < 8:
        return None
    last = rows[-1]["step"]
    target = (last // PASS_STEPS + 1) * PASS_STEPS
    x = np.array([r["step"] for r in rows], float)
    cs = np.linspace(0.05, 2.0, 40)
    bases = [np.vstack([np.ones_like(x), x ** -c]).T for c in cs]

    def fit(y):
        best = None
        for c, A in zip(cs, bases):
            coef = np.linalg.lstsq(A, y, rcond=None)[0]
            e = float(((A @ coef - y) ** 2).sum())
            if best is None or e < best[0]:
                best = (e, coef, c)
        _, (a, b), c = best
        return a + b * x ** -c, a + b * target ** -c

    rng = np.random.default_rng(1)
    est = {}
    for _, k, _ in COLS:
        y = np.array([(100.0 - r[k]) if k == "t" else r[k] for r in rows], float)
        fitted, mid = fit(y)
        res = y - fitted
        boots = [fit(fitted + rng.choice(res, size=len(res), replace=True))[1] for _ in range(200)]
        lo, hi = (float(v) for v in np.percentile(boots, [10, 90]))
        mid = float(mid)
        lo, hi = min(lo, mid * (1 - BACKTEST_ERR)), max(hi, mid * (1 + BACKTEST_ERR))   # the fit's own error
        if k == "t":
            mid, lo, hi = 100.0 - mid, 100.0 - hi, 100.0 - lo
        est[k] = [mid, lo, hi]
    return dict(pass_no=target // PASS_STEPS, step=target, from_step=rows[0]["step"], to_step=last,
                points=len(rows), est=est)


def main():
    while True:
        try:
            text = fetch()
            if text.strip():
                import hashlib, json
                d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "designs")
                ver = hashlib.md5(b"".join(open(os.path.join(d, f), "rb").read() for f in ("common.js", "rehearsal.html"))).hexdigest()[:10]
                payload = json.loads(timer(text, data(text))); payload["version"] = ver
                payload["forecast"] = forecast(payload)
                dj = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "exp_logs", "rehearsal", "deep.json")
                payload["deep"] = json.load(open(dj)) if os.path.exists(dj) else {}
                write(os.path.join(os.path.dirname(OUT), "rehearsal.json"), json.dumps(payload))
                # the design pages (static; copied every round because a rebuild of the control page empties dist/)
                d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "designs")
                for src, dst in (("common.js", "rehearsal_common.js"), ("rehearsal.html", None)):
                    write(os.path.join(os.path.dirname(OUT), dst or src), open(os.path.join(d, src)).read())
        except Exception as e:  # keep running through connection drops
            print(time.strftime("%F %T"), "error:", e, flush=True)
        time.sleep(20)


if __name__ == "__main__":
    main()
