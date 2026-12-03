import { useMemo, useState } from "react";
import { n, date, dur, signed, boundsName } from "@/lib/format";
import { Card, CardTitle, Stat } from "@/components/ui/card";
import { Bar } from "@/components/ui/progress";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";
import { LineChartBox, Sparkline } from "@/components/charts";
import { DataTable } from "@/components/DataTable";
import TrainMetrics from "./TrainMetrics";
import TrainLoss from "./TrainLoss";
import { LogButton } from "@/components/LogButton";
import { Grid, KV, LogCard, Pill, Chips } from "@/components/common";

const Head = ({ j, extra }) => (
  <Card>
    <CardTitle right={<Pill tone={j.running ? "good" : j.result === "H1" ? "good" : j.result === "H0" ? "bad" : "none"} dot>{j.running ? (j.kind === "train" ? "training" : "running") : j.result || (j.finished ? "finished" : "ended")}</Pill>}>{j.name}</CardTitle>
    <div className="-mt-1.5 text-[13px] text-muted-foreground">started {date(j.started)}{j.ended ? ` · ended ${date(j.ended)}` : ""}{extra}</div>
  </Card>
);

export function SprtView({ j }) {
  const s = j.last, b = j.bounds || [];
  if (!s) return <><Head j={j} /><Card>No games finished yet.</Card><SprtSettings j={j} /></>;
  const pos = Math.max(0, Math.min(100, (100 * (s.llr - s.lo)) / (s.hi - s.lo)));
  const H = j.history || [];
  return (
    <>
      <Head j={j} />
      <Grid>
        <Stat label="Elo" value={<>{signed(s.elo)}<span className="text-base font-semibold text-muted-foreground"> ± {s.err.toFixed(1)}</span></>}
          sub={<Tip content={`[${b.join(", ")}] Elo`}><span className="cursor-help border-b border-dotted border-muted-foreground">{boundsName(b[0], b[1])} bounds</span></Tip>} />
        <Stat label="LLR" value={s.llr.toFixed(2)}>
          <div className="relative my-3 h-2.5 rounded-full" style={{ background: "linear-gradient(90deg, rgb(var(--bad)/.25), rgb(var(--muted-fg)/.15) 50%, rgb(var(--good)/.25))" }}>
            <div className="absolute -top-[5px] h-5 w-1.5 -translate-x-1/2 rounded bg-primary ring-[3px] ring-card" style={{ left: `${pos}%` }} />
          </div>
          <div className="flex justify-between text-[13px] text-muted-foreground"><span>H0 {s.lo}</span><span>H1 {s.hi}</span></div>
        </Stat>
        <Stat label="games" value={n(s.games)} sub={<>W-L-D {n(s.w)} - {n(s.l)} - {n(s.d)}{j.games_per_hour ? <><br />{n(j.games_per_hour)} games per hour</> : null}
          {j.eta_min != null && j.running ? <><br /><Tip content="LLR drift per game since the start, extrapolated: very rough"><span className="cursor-help">rough guess: {j.eta_towards} in ~{dur(j.eta_min)}</span></Tip></> : null}</>} />
        <Stat label="pentanomial (game pairs)" value={<div className="mt-1.5 grid grid-cols-5 gap-1 text-center text-sm font-semibold">{["0", "½", "1", "1½", "2"].map((h, i) => <div key={h}><div className="lbl text-[11px] text-muted-foreground">{h}</div>{n(s.penta[i])}</div>)}</div>} />
      </Grid>
      <Card><CardTitle>LLR over games</CardTitle><LineChartBox data={H.map((p) => ({ x: p[0], y: p[3] }))} refs={[{ y: s.lo, label: `H0 ${s.lo}` }, { y: s.hi, label: `H1 ${s.hi}` }]} xLabel="games" yFmt={(v) => v.toFixed(2)} /></Card>
      <Card><CardTitle>Elo over games <span className="font-normal text-muted-foreground">(band = ± error)</span></CardTitle>
        <LineChartBox data={H.map((p) => ({ x: p[0], y: p[1], lo: p[1] - p[2], hi: p[1] + p[2] }))} band xLabel="games" yFmt={(v) => v.toFixed(1)} /></Card>
      <SprtSettings j={j} />
    </>
  );
}
const SprtSettings = ({ j }) => (
  <Card><CardTitle>Settings</CardTitle>
    <KV rows={[["engines", (j.engines || []).join(" vs ")], ["time per move", `${(j.time || []).join(" / ")} ms`], ["parallel games", j.threads], ["book", j.book],
      ["bounds", `[${(j.bounds || []).join(", ")}] Elo (${boundsName(...(j.bounds || []))})`], ["engine 1 options", <Chips items={j.opts1} />], ["engine 2 options", <Chips items={j.opts2} />], ["log", <>{j.log}<LogButton path={j.log} /></>]]} />
  </Card>
);

export function SpsaView({ j }) {
  const [filter, setFilter] = useState("");
  const [all, setAll] = useState(false);
  const t = j.totals || {}, games = (t.w || 0) + (t.l || 0) + (t.d || 0);
  const fin = j.eta_min != null && j.running ? Date.now() / 1000 + j.eta_min * 60 : null;
  const P = useMemo(() => (j.params || []).map((p) => ({ ...p, z: (p.value - p.default) / p.c_end })), [j.params]);
  const shown = P.filter((p) => !filter || p.name.toLowerCase().includes(filter.toLowerCase()));
  const zmax = Math.max(2, ...P.map((p) => Math.abs(p.z)));
  const cols = [
    { accessorKey: "name", header: "parameter" },
    { accessorKey: "default", header: "start" },
    { accessorKey: "value", header: "current", cell: (c) => c.getValue().toFixed(2) },
    { id: "rounded", header: "rounded", accessorFn: (p) => Math.round(p.value) },
    { id: "move", header: "movement", accessorFn: (p) => Math.abs(p.z), meta: { tip: "(current − start) / final step size" }, cell: (c) => signed(c.row.original.z, 2) },
    { id: "bar", header: "", enableSorting: false, meta: { className: "align-middle" }, cell: (c) => { const z = c.row.original.z, w = 50 * Math.min(1, Math.abs(z) / zmax);
        return <span className="relative inline-block h-1.5 w-[110px] rounded-full bg-muted-foreground/15 align-middle"><span className="absolute inset-y-0 rounded-full bg-primary" style={z >= 0 ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} /><span className="absolute -inset-y-[3px] left-1/2 w-[1.5px] bg-muted-foreground" /></span>; } },
    { id: "range", header: "range", enableSorting: false, cell: (c) => <span className="text-muted-foreground">{c.row.original.min} – {c.row.original.max}</span> },
    { id: "trend", header: "trend", enableSorting: false, meta: { tip: "θ over the iterations, dashed = start value" }, cell: (c) => <Sparkline points={c.row.original.hist} refY={c.row.original.default} /> },
  ];
  return (
    <>
      <Head j={j} extra={` · engine ${j.engine}`} />
      <Grid>
        <Stat label="iteration" value={<>{n(j.k)}<span className="text-base font-semibold text-muted-foreground"> / {n(j.iterations)}</span></>} sub={`${((100 * j.k) / (j.iterations || 1)).toFixed(1)} %`}>
          <Bar value={(100 * j.k) / (j.iterations || 1)} className="mt-2" thin />
        </Stat>
        <Stat label="games" value={n(games)} sub={`W-L-D ${n(t.w)} - ${n(t.l)} - ${n(t.d)} (θ+ vs θ−)`} />
        <Stat label="expected end" value={<span className="text-[22px]">{fin ? date(fin) : "–"}</span>} sub={j.eta_min != null ? `in ~${dur(j.eta_min)} · running for ${dur(j.elapsed_min)}` : null} />
        <Stat label="settings" value={<span className="text-sm font-normal leading-normal">{j.time} ms per move · {j.threads} parallel games<br />{j.book}</span>}>{j.extra?.length ? <div className="mt-1.5"><Chips items={j.extra} /></div> : null}</Stat>
      </Grid>
      <Card>
        <CardTitle right={<span className="flex gap-2"><Input className="h-8 w-48" placeholder="filter, e.g. RFP or SE_" value={filter} onChange={(e) => setFilter(e.target.value)} />
          {!filter && P.length > 15 && <Button size="sm" variant="outline" onClick={() => setAll(!all)}>{all ? "top 15" : `show all ${P.length}`}</Button>}</span>}>
          Parameters <span className="font-normal text-muted-foreground">({P.length} tuned{!all && !filter && P.length > 15 ? ", the 15 that moved most" : ""})</span>
        </CardTitle>
        <DataTable data={shown} columns={cols} initialSort={[{ id: "move", desc: true }]} limit={all || filter ? 0 : 15} getRowId={(p) => p.name} />
      </Card>
      {j.tuned_text && <Card><CardTitle>Tuned values (final)</CardTitle><pre className="log">{j.tuned_text}</pre></Card>}
      <Card><CardTitle>Files</CardTitle><KV rows={[["state", j.state], ["parameter log (csv)", j.logfile], ["output (log)", <>{j.out}<LogButton path={j.out} /></>]]} /></Card>
    </>
  );
}

export function TrainView({ j }) {
  const E = j.epochs || [], a = j.args || {}, s = j.step;
  const doneEp = E.length ? E[E.length - 1][0] + 1 : 0;
  const frac = (doneEp + (s ? s[1] / s[2] : 0)) / (j.max_epochs || 1);
  const fin = j.eta_min != null && j.running ? Date.now() / 1000 + j.eta_min * 60 : null;
  const best = E.length ? E.reduce((b, e) => (e[4] < b[4] ? e : b)) : null;
  return (
    <>
      <Head j={j} extra={<> · {j.net} net{j.run_full ? ` · ${j.run_full}` : ""}{a.resume ? " · resumed from checkpoint" : ""}</>} />
      <Grid>
        <Stat label="epoch" value={<>{s ? s[0] : doneEp}<span className="text-base font-semibold text-muted-foreground"> / {j.max_epochs} (0-based)</span></>}>
          {/* two bars: the whole run and the current epoch */}
          <div className="mt-2 grid grid-cols-[3.2rem_1fr_3.2rem] items-center gap-x-2 gap-y-1.5 text-[12px] tnum">
            <span className="lbl text-muted-foreground">run</span>
            <Bar value={100 * frac} thin />
            <span className="text-right font-semibold">{(100 * frac).toFixed(1)} %</span>
            <span className="lbl text-muted-foreground">epoch</span>
            <Bar value={s ? (100 * s[1]) / s[2] : 0} thin />
            <span className="text-right font-semibold">{s ? `${((100 * s[1]) / s[2]).toFixed(1)} %` : "–"}</span>
          </div>
          {s && <div className="mt-1 text-[13px] text-muted-foreground">step {n(s[1])} / {n(s[2])}</div>}
          {(() => {
            // time per epoch: measured on the finished epochs (incl. validation), else from the current speed
            const perEp = E.length ? E.slice(-3).reduce((a, e) => a + e[2], 0) / Math.min(3, E.length) : s && s[3] > 0 ? s[2] / s[3] : null;
            const left = s && s[3] > 0 ? (s[2] - s[1]) / s[3] : null;
            if (!perEp) return null;
            return <div className="text-[13px] text-muted-foreground">≈ {dur(perEp / 60)} per epoch{E.length ? "" : " (estimate)"}
              {left != null && j.running ? <> · this one ends in ~{dur(left / 60)} ({date(Date.now() / 1000 + left).slice(-5)})</> : null}</div>;
          })()}
        </Stat>
        <Stat label="speed" value={s ? s[3].toFixed(1) : E.length ? E[E.length - 1][3].toFixed(1) : "–"} sub={`batches per second${s ? " (now)" : " (last epoch)"}`} />
        <Stat label="validation loss" value={E.length ? E[E.length - 1][4].toFixed(4) : "–"} sub={best ? `best ${best[4].toFixed(4)} (epoch ${best[0]})` : null} />
        <Stat label="expected end" value={<span className="text-[22px]">{fin ? date(fin) : "–"}</span>} sub={fin ? `in ~${dur(j.eta_min)}` : null} />
      </Grid>
      <TrainLoss j={j} />
      <TrainMetrics run={j.run_full} epochsDone={E.length} />
      <Card><CardTitle>Settings</CardTitle>
        <KV rows={[["training data", `${a.train || "–"}${a.train_limit ? ` (first ${n(+a.train_limit)} positions)` : j.positions ? ` (${n(j.positions)} positions)` : ""}`], ["validation data", a.val || "–"], ["L1", a.l1 || "default"],
          ["learning rate", `${a.lr || "default"} · ${a.schedule || ""}${a.warmup ? ` · warm-up ${a.warmup}` : ""}`],
          j.net === "policy" && ["labels", `${a.label_mode || "hard"}${a.label_mode === "soft" ? `, T = ${a.temperature || 20}` : ""}`],
          ["exported nets", <>{j.quants} .quant files{j.last_quant ? <><br /><span className="text-muted-foreground">latest: {j.last_quant}</span></> : null}</>],
          ["log", <>{j.log}<LogButton path={j.log} /></>]]} />
      </Card>
    </>
  );
}
