// past runs per job kind (SPRT / tuning / training): replaces the old History tab
import { useEffect, useMemo, useState } from "react";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { Checkbox } from "@/components/ui/checkbox";
import { useCatalog, useStatus, post } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useUI } from "@/lib/store";
import { Button } from "@/components/ui/button";
import { GitMerge, Eraser } from "lucide-react";
import { n, shortDate, signed, boundsName } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Choice } from "@/components/ui/choice";
import { Tip } from "@/components/ui/tooltip";
import { DataTable } from "@/components/DataTable";
import { Pill, Chips, resultTone } from "@/components/common";

const RANK = { H1: 0, running: 1, stopped: 2, H0: 3 };
const limitText = (x) => {
  const nodes = (x.opts1 || []).concat(x.opts2 || []).map((o) => o.match(/^nodes=(\d+)$/)).find(Boolean);
  if (nodes) return `${n(+nodes[1])} nodes`;
  const t = (x.time || "").replace(" (fixed per move)", "").replace(/^(\d+) \1$/, "$1");
  return /fixed/.test(x.time || "") ? `${t} ms` : t;
};
const muted = { className: "text-muted-foreground" };

// H0: remove the rejected switches with Claude (review before commit)
function RemoveCell({ r }) {
  const ui = useUI();
  const rj = r.rjob, p = r.rplan || {};
  if (rj && (rj.state === "queued" || rj.state === "running" || rj.review === "pending"))
    return <Button size="sm" variant={rj.review === "pending" ? "default" : "outline"} title={rj.state === "queued" ? (rj.note || "waits for its turn in the tools lane") : undefined} onClick={() => ui.openRemoval(rj.id)}>
        {rj.review === "pending" ? "review" : rj.state === "queued" ? "removal queued" : <><span className="animate-pulse">●</span> Claude working</>}</Button>;
  // (a queued removal shows why it waits, e.g. "waits for the review of …", as the button's tooltip)
  if (rj?.review === "committed") return <Pill tone="good">removed {rj.commit}</Pill>;
  if (p.state === "removed") return <Tip content={p.reason}><span className="cursor-help"><Pill>removed</Pill></span></Tip>;
  if (p.state !== "removable") return null;
  const go = async () => {
    const ok = await ui.confirm({
      title: `Remove ${p.names.join(", ")} from the engine?`,
      text: <div className="space-y-2 text-sm">
        <div>The SPRT {r.name} rejected it (H0); project rule: remove it completely.</div>
        <ol className="list-decimal space-y-0.5 pl-5 text-muted-foreground">
          <li>Claude (headless, your login) removes the switch, its code paths, the Params.h entry and helpers. It may edit, build and run the bench; it cannot commit.</li>
          <li>The page then builds all engines and checks that the bench is unchanged.</li>
          <li>You review the diff and commit or discard it. Until then no build or merge starts.</li>
        </ol>
        {rj?.result && <div className="text-xs text-muted-foreground">last attempt: {rj.result}{rj.review ? ` (${rj.review})` : ""}</div>}
      </div>,
      confirmLabel: "Start the removal",
    });
    if (ok) post("/api/queue/remove", { log: r.log });
  };
  return <Button size="sm" variant="outline" onClick={go}><Eraser className="h-3.5 w-3.5" /> remove</Button>;
}

// merge a passed SPRT into the engine: new defaults / embedded net, rebuild, bench, git commit
function MergeCell({ r, merged, busy }) {
  const ui = useUI();
  if (merged) return <Tip content={`${merged.change} · ${shortDate(merged.when)}`}><span><Pill tone="good">merged {merged.commit}</Pill></span></Tip>;
  if (r.result !== "H1") return null;
  if (busy) return <Pill tone="info">{busy}</Pill>;
  const plan = r.plan || { state: "mergeable", changes: [] };
  const LABEL = { defaults: ["already default", "none"], outdated: ["outdated", "warn"], manual: ["merge by hand", "none"] };
  if (plan.state !== "mergeable") {
    const [label, tone] = LABEL[plan.state] || [plan.state, "none"];
    return <Tip content={plan.reason}><span className="cursor-help"><Pill tone={tone}>{label}</Pill></span></Tip>;
  }
  const go = async () => {
    const ok = await ui.confirm({
      title: `Merge ${r.name} into the engine?`,
      text: <div className="space-y-2 text-sm">
        <div className="font-semibold text-foreground">Changes</div>
        <ul className="space-y-0.5 font-mono text-[12.5px] text-foreground">
          {plan.changes.map((c) => <li key={c.name}>{c.name}: {String(c.old)} → <b>{String(c.new)}</b></li>)}
        </ul>
        <ol className="list-decimal space-y-0.5 pl-5 text-muted-foreground">
          <li>Parameters become the new defaults in types.h; a net is embedded (permutation, NetPack, INCBIN).</li>
          <li>MainEngine, -vnni and -avx512 are rebuilt; every bench must equal the bench of the current engine with these options.</li>
          <li>The bench reference is updated and one git commit is made (no push).</li>
        </ol>
        <div className="text-muted-foreground">Needs: no uncommitted changes in the engine sources. Anything unexpected restores the files and nothing is committed.</div>
      </div>,
      confirmLabel: "Merge and commit",
    });
    if (ok) post("/api/queue/merge", { log: r.log });
  };
  return <Button size="sm" variant="outline" onClick={go}><GitMerge className="h-3.5 w-3.5" /> merge</Button>;
}

export function PastSprts() {
  const ui = useUI();
  const { data } = useCatalog("history", 30000);
  const st = useStatus();
  const mergeJobs = (st?.control?.queue || []).filter((j) => j.kind === "merge");
  const busyFor = (log) => { const j = mergeJobs.find((x) => x.sprt_log === log && (x.state === "queued" || x.state === "running")); return j ? (j.state === "running" ? "merging…" : "merge queued") : null; };
  const lastFail = (log) => mergeJobs.filter((x) => x.sprt_log === log && x.state === "done" && /^not merged|failed/.test(x.result || "")).pop();
  const [q, setQ] = useState(""), [res, setRes] = useState("");
  const all = useMemo(() => (data?.sprt || []).map((x) => ({
    name: x.name.replace(/_sprt(_[a-z0-9]+)?$/i, ""), result: x.result, ended: x.ended, elo: x.last.elo, err: x.last.err, llr: x.last.llr,
    games: x.last.games, bounds: [x.elo0, x.elo1], limit: limitText(x), book: (x.book || "").replace(".book", ""), opts1: x.opts1, opts2: x.opts2, log: x.log, plan: x.merge_plan, recorded: x.games,
    rplan: x.remove_plan, rjob: x.remove_job })), [data]);
  const list = all.filter((r) => (!res || r.result === res) && (!q || `${r.name} ${r.opts1.join(" ")} ${r.opts2.join(" ")} ${r.book}`.toLowerCase().includes(q.toLowerCase())));
  const cols = [
    { accessorKey: "name", header: "test", cell: (c) => <b>{c.getValue()}</b>, meta: { wrap: true, className: "min-w-[90px] max-w-[180px] [overflow-wrap:anywhere]" } },
    { id: "result", header: "result", accessorFn: (r) => RANK[r.result] ?? 9, cell: (c) => <Pill tone={resultTone({ result: c.row.original.result, kind: "sprt", state: "done", stopped: c.row.original.result === "stopped" })}>{c.row.original.result}</Pill> },
    { id: "elo", header: "Elo / LLR", accessorFn: (r) => r.elo, cell: (c) => { const r = c.row.original; return <>{signed(r.elo)} <span className="text-muted-foreground">± {r.err.toFixed(1)}</span><div className="text-muted-foreground">LLR {r.llr.toFixed(2)}</div></>; } },
    { accessorKey: "games", header: "games", cell: (c) => n(c.getValue()) },
    { id: "bounds", header: "bounds", enableSorting: false, meta: { align: "left" }, cell: (c) => { const b = c.row.original.bounds; return <Tip content={`[${b[0]}, ${b[1]}] Elo`}><span className="cursor-help border-b border-dotted border-muted-foreground text-[13px]">{boundsName(b[0], b[1])}</span></Tip>; } },
    { accessorKey: "limit", header: "limit", enableSorting: false, meta: { narrow: false, align: "left", wrap: true, className: "text-muted-foreground min-w-[64px]" } },
    { accessorKey: "book", header: "book", enableSorting: false, meta: { narrow: false, align: "left", wrap: true, className: "text-muted-foreground [overflow-wrap:anywhere] min-w-[90px] max-w-[150px]" },
      cell: (c) => (c.getValue() || "").replace(/_/g, "_\u200b") },
    { id: "opts", header: "engine 1 options", enableSorting: false, meta: { align: "left", wrap: true, className: "min-w-[150px] max-w-[300px]" },
      cell: (c) => { const r = c.row.original; return <><Chips items={r.opts1} max={4} />{r.opts2?.length ? <div className="mt-1 text-xs text-muted-foreground">engine 2: <Chips items={r.opts2} max={3} /></div> : null}</>; } },
    { accessorKey: "ended", header: "ended", cell: (c) => <span className="text-muted-foreground">{shortDate(c.getValue())}</span> },
    { id: "lost", header: "lost games", enableSorting: false, cell: (c) => { const g = c.row.original.recorded; return g ? (
        <Button size="sm" variant="outline" title={`${g.n} recorded games: engine 1 won ${g.won}, lost ${g.lost}, drew ${g.draw}. Opens the lost ones in the Engine tab's game analysis.`}
          onClick={() => ui.openEngineGames(g.path, "lost")}>{g.lost} lost</Button>) : null; } },
    { id: "merge", header: "merge / remove", enableSorting: false, cell: (c) => { const r = c.row.original, f = lastFail(r.log); return <>
        {r.result === "H0" ? <RemoveCell r={r} /> : <MergeCell r={r} merged={data?.merged?.[r.log]} busy={busyFor(r.log)} />}
        {f && !data?.merged?.[r.log] && !busyFor(r.log) && <div className="mt-1 max-w-[220px] whitespace-normal text-xs text-bad">{f.result}</div>}</>; } },
  ];
  const results = [...new Set(all.map((r) => r.result))];
  return (
    <Card>
      <CardTitle right={<span className="flex flex-wrap gap-2">
        <Input className="h-9 w-56" placeholder="search name, option, book" value={q} onChange={(e) => setQ(e.target.value)} />
        <Choice size="sm" value={res} onChange={setRes} options={[{ value: "", label: `all (${all.length})` }, ...results.map((r) => ({ value: r, label: `${r} (${all.filter((x) => x.result === r).length})` }))]} />
      </span>}>Past SPRTs <span className="font-normal text-muted-foreground">({list.length} of {all.length})</span></CardTitle>
      {!data ? <div className="text-sm text-muted-foreground">loading…</div> : <DataTable data={list} columns={cols} initialSort={[{ id: "ended", desc: true }]} />}
    </Card>
  );
}

export function PastTunings() {
  const { data } = useCatalog("history", 30000);
  const rows = (data?.spsa || []).filter((x) => !x.running).map((x) => ({ ...x, done: x.k >= (x.iterations || 1) }));
  const cols = [
    { accessorKey: "name", header: "run", cell: (c) => <b>{c.getValue()}</b> },
    { id: "state", header: "state", accessorFn: (r) => (r.done ? 0 : 1), cell: (c) => <Pill tone={c.row.original.done ? "none" : "warn"}>{c.row.original.done ? "finished" : "stopped"}</Pill> },
    { id: "it", header: "iterations", accessorFn: (r) => r.k, cell: (c) => `${n(c.row.original.k)} / ${n(c.row.original.iterations)}` },
    { accessorKey: "tuned", header: "parameters" },
    { accessorKey: "time", header: "ms / move" },
    { accessorKey: "book", header: "book", enableSorting: false, meta: { narrow: false, align: "left", ...muted }, cell: (c) => (c.getValue() || "").replace(".book", "") },
    { accessorKey: "engine", header: "engine", enableSorting: false, meta: { narrow: false, align: "left", ...muted } },
    { accessorKey: "ended", header: "last update", cell: (c) => <span className="text-muted-foreground">{shortDate(c.getValue())}</span> },
  ];
  return (
    <Card>
      <CardTitle>Past tuning runs <span className="font-normal text-muted-foreground">({rows.length})</span></CardTitle>
      {!data ? <div className="text-sm text-muted-foreground">loading…</div> : <DataTable data={rows} columns={cols} initialSort={[{ id: "ended", desc: true }]} />}
    </Card>
  );
}

// ---- comparison of training runs: every epoch on the common validation set (auto-evaluation)
// categorical slots 1-6 of the validated reference palette (light / dark), fixed order
const RUN_COLORS_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"];
const RUN_COLORS_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"];
// slot 0 (blue) = the running training; compared runs use slots 1-5
export const runColors = () => (document.documentElement.classList.contains("dark") ? RUN_COLORS_DARK : RUN_COLORS_LIGHT);
export const cmpColor = (i) => runColors()[(i % 5) + 1];
const METRICS = {
  policy: [["regret", "regret", false], ["top1_tie10", "top-1 tie 10", true], ["top1_tie5", "top-1 tie 5", true], ["ce_hard", "CE", false],
           ["blunder50", "blunders > 50", false], ["pmax", "pmax", null], ["entropy", "entropy", null]],
  value: [["loss", "loss", false], ["mae_cp", "MAE (cp)", false], ["sign_acc", "sign accuracy", true], ["value_acc", "value accuracy", true],
          ["value_regret", "value regret", false]],
};
const runSize = (run) => { const m = run.match(/_(\d+(?:\.\d+)?)M$/); return m ? +m[1] * 1e6 : null; };

function CompareRuns({ runs, onClear }) {
  const kind = runs[0]?.kind;
  const [metric, setMetric] = useState(METRICS[kind][0][0]);
  const [xMode, setX] = useState("epoch");
  useEffect(() => { if (!METRICS[kind].some(([k]) => k === metric)) setMetric(METRICS[kind][0][0]); }, [kind]);
  const [, label, higherBetter] = METRICS[kind].find(([k]) => k === metric) || METRICS[kind][0];
  const series = runs.map((r, i) => ({ run: r.run, color: cmpColor(i), data: r.files.filter((f) => f.eval?.[metric] != null).map((f) => ({
    x: xMode === "epoch" ? f.epoch : ((f.epoch + 1) * (runSize(r.run) || 0)) / 1e6, y: f.eval[metric] })) }));
  const fmtY = (v) => (Math.abs(v) < 0.1 ? v.toFixed(4) : Math.abs(v) < 10 ? v.toFixed(3) : v.toFixed(2));
  return (
    <Card>
      <CardTitle right={<Button size="sm" variant="outline" onClick={onClear}>clear selection</Button>}>
        Compare {runs.length} {kind} runs <span className="font-normal text-muted-foreground">(every epoch on the common validation set, engine int8)</span></CardTitle>
      <div className="mb-3 flex flex-wrap items-center gap-x-6 gap-y-2">
        <Choice size="sm" value={metric} onChange={setMetric} options={METRICS[kind].map(([k, l]) => ({ value: k, label: l }))} />
        <Choice size="sm" value={xMode} onChange={setX} options={[{ value: "epoch", label: "x: epoch" }, { value: "pos", label: "x: positions trained" }]} />
        {higherBetter != null && <span className="text-xs text-muted-foreground">{higherBetter ? "higher is better" : "lower is better"}</span>}
      </div>
      <div className="h-[300px]">
        <ResponsiveContainer>
          <LineChart margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} allowDuplicatedCategory={false} tickLine={false}
              tickFormatter={(v) => (xMode === "epoch" ? v : v >= 1000 ? `${(v / 1000).toFixed(1)}B` : `${Math.round(v)}M`)} />
            <YAxis width={62} domain={["auto", "auto"]} tickFormatter={fmtY} tickLine={false} axisLine={false} />
            <Tooltip contentStyle={{ background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5 }}
              labelFormatter={(v) => (xMode === "epoch" ? `epoch ${v}` : `${n(v)}M positions`)} formatter={(v, name) => [fmtY(v), name]} />
            <Legend wrapperStyle={{ fontSize: 12.5 }} />
            {series.map((sr) => <Line key={sr.run} data={sr.data} dataKey="y" name={sr.run} stroke={sr.color} strokeWidth={2}
              dot={{ r: 2.5, strokeWidth: 0, fill: sr.color }} activeDot={{ r: 5 }} isAnimationActive={false} />)}
          </LineChart>
        </ResponsiveContainer>
      </div>
      {xMode === "pos" && series.some((sr, i) => !runSize(runs[i].run)) && <p className="mt-1 text-xs text-warn">The run size is not known for some runs (no _NNN.NM in the name): their x values are 0.</p>}
    </Card>
  );
}

export function PastTrainings() {
  const { data } = useCatalog("nets", 60000);
  const [kind, setKind] = useState("");
  // runs to compare (same net type, at most 6); ?cmp=run1,run2 preselects (bookmarks, tests)
  const ui = useUI();
  const sel = ui.cmpRuns, setSel = ui.setCmpRuns;   // shared with the Validation metrics chart
  const stx = useStatus();
  const running = (stx?.jobs || []).find((j) => j.kind === "train" && j.running);
  const trainingNow = !!running;
  // while a training runs: its net type is preselected and only that type can be compared
  const trainKind = running ? running.net || running.args?.net || null : null;
  useEffect(() => {
    if (!trainKind || !data) return;   // only with the run list: before it, every selection would look unknown
    setKind(trainKind);
    setSel((x) => x.filter((y) => (data?.nets || []).find((z) => z.run === y)?.kind === trainKind));
  }, [trainKind, !!data]);
  const toggle = (r) => (trainKind && r.kind !== trainKind) || (running && r.run === running.run_full) ? null : setSel((x) => x.includes(r.run) ? x.filter((y) => y !== r.run)
    : [...x.filter((y) => (data?.nets || []).find((z) => z.run === y)?.kind === r.kind), r.run].slice(-5));
  const selRuns = sel.map((x) => (data?.nets || []).find((z) => z.run === x)).filter(Boolean);
  // runs with epoch nets (embedded ones included: they are trainings too); not the "(embedded)" file entries
  const rows = (data?.nets || []).filter((r) => !r.empty && !/\(embedded\)$/.test(r.run) && (r.kind === "policy" || r.kind === "value") && (!kind || r.kind === kind)).map((r) => {
    const ev = r.files.filter((f) => f.eval);
    const best = r.kind === "policy" ? ev.sort((a, b) => a.eval.regret - b.eval.regret)[0] : ev.sort((a, b) => a.eval.loss - b.eval.loss)[0];
    return { run: r.run, kind: r.kind, epochs: r.files.length, mtime: r.mtime, best, embedded: r.embedded,
      key: best ? (r.kind === "policy" ? best.eval.regret : best.eval.loss) : null };
  });
  const cols = [
    { id: "cmp", header: "compare", enableSorting: false, cell: (c) => { const r = c.row.original, i = sel.indexOf(r.run);
      const self = running && r.run === running.run_full;   // the running training is already in the chart
      const other = (trainKind && r.kind !== trainKind) || self;
      return <label className={cn("inline-flex items-center gap-1.5", other ? "cursor-not-allowed opacity-40" : "cursor-pointer")}
        title={self ? "this run is training: it is already shown in the Validation metrics chart" : other ? `a ${trainKind} net is training: only ${trainKind} runs can be compared with it` : "compare (up to 5 runs of one net type; while a training runs they appear in its Validation metrics chart)"}>
        <Checkbox checked={i >= 0} disabled={!!other} onCheckedChange={() => toggle(r)} />
        {i >= 0 && <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: cmpColor(i) }} />}</label>; } },
    { accessorKey: "run", header: "run", cell: (c) => <><b>{c.getValue()}</b>{c.row.original.embedded && <span className="ml-2 rounded-full bg-primary/15 px-2 py-0.5 text-[11px] font-semibold text-primary">embedded</span>}</>, meta: { align: "left", wrap: true, className: "break-words" } },
    { accessorKey: "kind", header: "net", meta: { align: "left" } },
    { accessorKey: "epochs", header: "epochs" },
    { id: "best", header: "best (common validation set)", accessorFn: (r) => r.key ?? 1e9, sortDescFirst: false,
      cell: (c) => { const r = c.row.original; if (!r.best) return <span className="text-muted-foreground">{data?.auto_eval?.unavailable ? "not evaluated here (see the training's validation)" : "waiting for evaluation"}</span>;
        return r.kind === "policy" ? <>regret <b>{r.best.eval.regret?.toFixed(2) ?? "–"}</b> <span className="text-muted-foreground">(epoch {r.best.epoch}{r.best.eval_src ? `, ${r.best.eval_src}` : ""})</span></>
          : <>loss <b>{r.best.eval.loss.toFixed(5)}</b> <span className="text-muted-foreground">(epoch {r.best.epoch}{r.best.eval_src ? `, ${r.best.eval_src}` : ""})</span></>; } },
    { accessorKey: "mtime", header: "last epoch", cell: (c) => <span className="text-muted-foreground">{shortDate(c.getValue())}</span> },
  ];
  return (
    <>
    {/* while a training runs, the selection is drawn into its Validation metrics chart instead */}
    {selRuns.length > 0 && !trainingNow && <CompareRuns runs={selRuns} onClear={() => setSel([])} />}
    <Card>
      <CardTitle right={<Choice size="sm" value={kind} onChange={setKind} options={[{ value: "", label: "all nets" }, { value: "policy", label: "policy" }, { value: "value", label: "value" }]} />}>
        Past training runs <span className="font-normal text-muted-foreground">({rows.length}; details in the <a className="text-primary" href="#nets">Network</a> tab)</span>
      </CardTitle>
      {!data ? <div className="text-sm text-muted-foreground">loading…</div> : <DataTable data={rows} columns={cols} initialSort={[{ id: "mtime", desc: true }]} />}
    </Card>
    </>
  );
}
