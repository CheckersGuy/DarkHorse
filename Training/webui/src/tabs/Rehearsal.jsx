import { useEffect, useState } from "react";
import { Card, CardTitle, Stat } from "@/components/ui/card";
import { Choice } from "@/components/ui/choice";
import { Bar } from "@/components/ui/progress";
import { Grid, Pill } from "@/components/common";
import { cn } from "@/lib/utils";

// Rehearsal tab: the 8 x 512 transformer run on a rented GPU. Data = /rehearsal.json, written every 20 s at home by
// Training/scripts/rehearsal/reh_page.py from the machine's training log (every validation, trained + EMA weights).

function useRehearsal() {
  const [d, setD] = useState(null);
  useEffect(() => {
    let on = true;
    const load = () => fetch("/rehearsal.json?" + Date.now()).then((r) => r.json()).then((x) => on && setD(x)).catch(() => {});
    load();
    const t = setInterval(load, 10000);
    return () => { on = false; clearInterval(t); };
  }, []);
  return d;
}

function useNow() {
  const [t, setT] = useState(Date.now() / 1000);
  useEffect(() => { const i = setInterval(() => setT(Date.now() / 1000), 1000); return () => clearInterval(i); }, []);
  return t;
}

const mmss = (x) => { x = Math.max(0, Math.round(x)); return `${Math.floor(x / 60)}:${String(x % 60).padStart(2, "0")}`; };

function Timer({ t, waiting }) {
  const now = useNow();
  if (waiting)
    return (
      <Card>
        <div className="text-[15px]"><Pill tone="warn">waiting for data</Pill> <span className="ml-2">the main run waits for chunk <b>{waiting}</b> (relabelling at home, then the push); the next validation follows once it has arrived and been trained</span></div>
      </Card>
    );
  if (!t || !t.last_at || !t.interval) return null;
  const done = now - t.last_at, left = t.interval - done;
  const eta = new Date((t.last_at + t.interval) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return (
    <Card>
      <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-[15px]">Next validation: step <b className="tnum">{t.next_step.toLocaleString()}</b></div>
        <div className="text-[15px] tnum">{left > 0 ? <>in <b>{mmss(left)}</b> · ~{eta}</> : <><b>any moment</b> (overdue {mmss(-left)})</>}</div>
      </div>
      <Bar value={(done / t.interval) * 100} />
      <div className="mt-2 text-[12.5px] text-muted-foreground">
        every 2,400 steps · interval {mmss(t.interval)} {t.measured ? "(measured)" : "(estimated from the speed)"} · ±20 s
      </div>
    </Card>
  );
}

function Delta({ x, key_, ref_ }) {
  const d = (x / ref_[key_] - 1) * 100;
  const better = key_ === "t" ? d > 0 : d < 0;
  return <div className={cn("text-[11.5px] font-semibold", better ? "text-good" : "text-bad")}>{d > 0 ? "+" : ""}{d.toFixed(1)} %</div>;
}

function RunTable({ run, cols, ref_, filter }) {
  const rows = run.rows.filter((r) => filter === "all" || (filter === "ema" ? r.ema : !r.ema)).slice().reverse();
  const best = {};
  for (const [, k] of cols) {
    const v = rows.map((r) => r[k]);
    if (v.length) best[k] = k === "t" ? Math.max(...v) : Math.min(...v);
  }
  return (
    <Card>
      <CardTitle>{run.name}</CardTitle>
      <div className="w-full overflow-x-auto rounded-lg border">
        <table className="w-full border-separate border-spacing-0 text-[14px] tnum">
          <thead>
            <tr>
              {["step", "passes", "lr", "weights", ...cols.map((c) => c[0])].map((h, i) => (
                <th key={h} className={cn("sticky top-0 whitespace-nowrap border-b bg-muted px-3 py-2.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground", i === 0 || i === 3 ? "text-left" : "text-right")}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.step + (r.ema ? "e" : "t")} className={cn("transition-colors hover:bg-primary/[.04]", r.ema && "bg-primary/[.03]")}>
                <td className="whitespace-nowrap border-b px-3 py-2 text-left font-semibold">{r.step.toLocaleString()}</td>
                <td className="whitespace-nowrap border-b px-3 py-2 text-right">{r.passes.toFixed(3)}</td>
                <td className="whitespace-nowrap border-b px-3 py-2 text-right text-muted-foreground">{r.lr}</td>
                <td className="whitespace-nowrap border-b px-3 py-2 text-left"><Pill tone={r.ema ? "info" : "none"}>{r.ema ? "EMA" : "trained"}</Pill></td>
                {cols.map(([, k, dec]) => (
                  <td key={k} className={cn("whitespace-nowrap border-b px-3 py-2 text-right", r[k] === best[k] && "shadow-[inset_3px_0_0_rgb(var(--good))]")}>
                    <div className="font-semibold">{r[k].toFixed(dec)}</div>
                    <Delta x={r[k]} key_={k} ref_={ref_} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function Forecast({ f, cols, ref_ }) {
  if (!f || !f.est) return null;
  return (
    <Card>
      <CardTitle right={<span className="text-[12.5px] text-muted-foreground">fit on {f.points} EMA validations, steps {f.from_step.toLocaleString()}–{f.to_step.toLocaleString()} · updates with every validation</span>}>
        Estimate for the end of pass {f.pass_no} <span className="font-normal text-muted-foreground">(step {f.step.toLocaleString()}, EMA, before decay)</span>
      </CardTitle>
      <div className="grid gap-x-8 gap-y-4 [grid-template-columns:repeat(auto-fit,minmax(150px,1fr))]">
        {cols.filter(([, k]) => f.est[k]).map(([label, k, dec]) => {
          const [mid, lo, hi] = f.est[k];
          const d = (mid / ref_[k] - 1) * 100, better = k === "t" ? d > 0 : d < 0;
          return (
            <div key={k}>
              <div className="text-[12.5px] text-muted-foreground">{label}</div>
              <div className="tnum text-[22px] font-bold leading-tight">{mid.toFixed(dec)}</div>
              <div className="tnum text-[12px] text-muted-foreground">{lo.toFixed(dec)} – {hi.toFixed(dec)}</div>
              <div className={cn("tnum text-[12px] font-semibold", better ? "text-good" : "text-bad")}>{d > 0 ? "+" : ""}{d.toFixed(1)} % vs old final</div>
            </div>
          );
        })}
      </div>
      <div className="mt-3 text-[12px] text-muted-foreground">Saturating power law (y = a + b · step^−c) over all EMA validations after the warm-up; in a backtest on this run it predicted 100k steps ahead within ±1–3 %. Range = bootstrap of the fit, at least ±3 % (the backtest error). It cannot know about decay or a new pass.</div>
    </Card>
  );
}

function DeepSets({ deep }) {
  const names = Object.keys(deep || {});
  if (!names.length) return null;
  const sets = ["deep40k", "deep40k_rv", "19+", "13-16"];
  const ref = deep["old 8x512 final"];
  const best = {};
  for (const st of sets) for (const k of ["regret", "value"]) best[st + k] = Math.min(...names.map((n) => deep[n].sets[st][k]));
  const order = names.slice().sort((a, b) => (a === "old 8x512 final" ? -1 : b === "old 8x512 final" ? 1 : (deep[a].at < deep[b].at ? -1 : 1)));
  const cellCls = "whitespace-nowrap border-b px-3 py-2 text-right";
  return (
    <Card>
      <CardTitle right={<span className="text-[12.5px] text-muted-foreground">labels from far deeper searches no net was trained on · checked every 4 h + each decay branch</span>}>
        Deep sets <span className="font-normal text-muted-foreground">(regret / value loss)</span>
      </CardTitle>
      <div className="w-full overflow-x-auto rounded-lg border">
        <table className="w-full border-separate border-spacing-0 text-[14px] tnum">
          <thead>
            <tr>
              <th className="border-b bg-muted px-3 py-2.5 text-left text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground">net</th>
              <th className="border-b bg-muted px-3 py-2.5 text-right text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground">step</th>
              {sets.map((st) => <th key={st} className="border-b bg-muted px-3 py-2.5 text-right text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground">{st}</th>)}
            </tr>
          </thead>
          <tbody>
            {order.map((n) => {
              const r = deep[n], isRef = n === "old 8x512 final";
              return (
                <tr key={n} className={cn("transition-colors hover:bg-primary/[.04]", isRef && "bg-muted/50")}>
                  <td className="border-b px-3 py-2 text-left"><div className="font-semibold">{n}</div><div className="text-[11.5px] text-muted-foreground">{r.note}</div></td>
                  <td className={cellCls}>{r.step ? r.step.toLocaleString() : "–"}</td>
                  {sets.map((st) => {
                    const x = r.sets[st];
                    const d = (k) => (isRef || !ref ? null : (x[k] / ref.sets[st][k] - 1) * 100);
                    const badge = (k) => { const v = d(k); return v == null ? null : <span className={cn("ml-1 text-[11px] font-semibold", v < 0 ? "text-good" : "text-bad")}>{v > 0 ? "+" : ""}{v.toFixed(1)}%</span>; };
                    return (
                      <td key={st} className={cellCls}>
                        <div className={cn("font-semibold", x.regret === best[st + "regret"] && "text-good")}>{x.regret.toFixed(2)}{badge("regret")}</div>
                        <div className={cn("text-[12px] text-muted-foreground", x.value === best[st + "value"] && "text-good")}>{x.value.toFixed(5)}{badge("value")}</div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2.5 text-[12px] text-muted-foreground">deep40k / deep40k_rv: 40,000 positions, 50k nodes per move; 19+ and 13–16: 1,000 positions each, 200k nodes per move (±2–3 regret). new.val's regret favours the old net (its own November labels).</div>
    </Card>
  );
}

export default function Rehearsal() {
  const d = useRehearsal();
  const [filter, setFilter] = useState(() => { try { return localStorage.getItem("dh-reh-filter") || "all"; } catch { return "all"; } });
  const pick = (f) => { setFilter(f); try { localStorage.setItem("dh-reh-filter", f); } catch {} };
  if (!d) return <div className="text-sm text-muted-foreground">Waiting for the rehearsal data (/rehearsal.json)…</div>;
  const s = d.status, ref_ = d.ref, cols = d.cols;
  const age = (Date.now() - new Date(s.updated.replace(" ", "T")).getTime()) / 1000;
  return (
    <div className="space-y-[18px]">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-bold tracking-tight">Rehearsal 8×512</h1>
          <div className="text-[13.5px] text-muted-foreground">relabelled chunks 1–100 · 3 passes · WSD · updated {s.updated.slice(11)}
            {s.restarts > 0 && <span className="ml-1"> · {s.restarts} restart{s.restarts > 1 ? "s" : ""} (recovered)</span>}
            {age > 180 && <span className="ml-2 font-semibold text-warn">(no update for {Math.round(age / 60)} min)</span>}</div>
        </div>
        <Choice value={filter} onChange={pick} options={[{ value: "all", label: "All" }, { value: "trained", label: "Trained" }, { value: "ema", label: "EMA" }]} />
      </div>
      {s.errors > 0 && (
        <Card className="tone-bad border"><b>{s.errors} error line(s) in the training log.</b> Last: <span className="font-mono text-[12.5px]">{s.last_error}</span></Card>
      )}
      <Forecast f={d.forecast} cols={cols} ref_={ref_} />
      <DeepSets deep={d.deep} />
      <Grid>
        <Stat label="step" value={s.step ? s.step.toLocaleString() : "–"} sub={s.passes != null ? `${s.passes.toFixed(3)} of 3 passes` : null} />
        <Stat label="learning rate" value={s.lr || "–"} sub={s.step < 29268 ? "warmup until step 29,268" : "constant (WSD)"} />
        <Stat label="speed" value={s.speed ? `${(s.speed / 1000).toFixed(1)}k` : "–"} sub="positions / s" />
        <Stat label="chunks on the machine" value={s.chunks != null ? `${s.chunks} / 100` : "–"} sub={`GPU ${s.gpu || "–"}`} />
      </Grid>
      <Timer t={s.timer} waiting={s.waiting_for} />
      <Card>
        <CardTitle>Reference · old 8×512, final <span className="font-normal text-muted-foreground">(one pass over the 1B set)</span></CardTitle>
        <div className="flex flex-wrap gap-x-9 gap-y-3">
          {cols.map(([label, k]) => (
            <div key={k}><div className="text-[12.5px] text-muted-foreground">{label}</div><div className="tnum text-[20px] font-bold">{ref_[k]}</div></div>
          ))}
        </div>
      </Card>
      {d.runs.filter((r) => r.rows.length).map((run) => <RunTable key={run.name} run={run} cols={cols} ref_={ref_} filter={filter} />)}
    </div>
  );
}
