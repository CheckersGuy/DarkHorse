import { useEffect, useState } from "react";
import { useQuery, useQueries } from "@tanstack/react-query";
import { cn } from "@/lib/utils";
import { Card, CardTitle } from "@/components/ui/card";
import { LineChartBox } from "@/components/charts";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { useCatalog } from "@/lib/api";
import { useUI } from "@/lib/store";
import { runColors, cmpColor } from "./Past";

// TensorBoard tag -> metric of the automatic evaluation (same validation set) for compared runs
const EVAL_KEY = { "val/loss": "loss", "val/mae_cp": "mae_cp", "val/sign_acc": "sign_acc", "val/value_acc": "value_acc",
  "val/value_regret": "value_regret", "val/bias": "bias", "val/regret_mean": "regret", "val/top1_tie_aware": "top1_tie10",
  "val/top1_tie5": "top1_tie5", "val/ce_hard": "ce_hard", "val/blunder_rate": "blunder50", "val/confidence": "pmax",
  "val/pred_entropy": "entropy" };
const tipStyle = { background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5 };

// label, digits, which direction is better ("low" / "high" / none)
const META = {
  "val/loss": ["validation loss", 4, "low"], "val/top1": ["top-1", 4, "high"], "val/top2": ["top-2", 4, "high"], "val/top3": ["top-3", 4, "high"],
  "val/top1_tie_aware": ["top-1 (tie 10)", 4, "high"], "val/top1_tie5": ["top-1 (tie 5)", 4, "high"],
  "val/top2_tie_aware": ["top-2 (tie 10)", 4, "high"], "val/top3_tie_aware": ["top-3 (tie 10)", 4, "high"],
  "val/regret_mean": ["regret", 2, "low"], "val/blunder_rate": ["blunder rate", 4, "low"], "val/expected_regret": ["expected regret", 2, "low"],
  "val/p_best": ["p(best move)", 4, "high"], "val/confidence": ["confidence (pmax)", 4], "val/pred_entropy": ["entropy (net)", 4], "val/target_entropy": ["entropy (labels)", 4],
  "val/ce_hard": ["cross-entropy (hard)", 4, "low"], "val/ce_soft": ["cross-entropy (soft)", 4, "low"], "val/kl_soft": ["KL (soft labels)", 4, "low"],
  "val/labeled_frac": ["labelled fraction", 4], "val/avg_moves": ["moves per position", 2],
  "val/mae_cp": ["MAE (cp)", 2, "low"], "val/sign_acc": ["sign accuracy", 4, "high"], "val/bias": ["bias", 4], "val/pred_mean": ["mean prediction", 4],
  "val/target_mean": ["mean target", 4], "val/value_acc": ["value accuracy (tie 10)", 4, "high"], "val/value_regret": ["value regret", 2, "low"],
  "val/train_loss": ["training loss (epoch mean)", 4, "low"],
  // --avg runs: the same metrics for the averaged weights
  "val_ema/loss": ["EMA: validation loss", 4, "low"], "val_swa/loss": ["SWA: validation loss", 4, "low"],
  "val_ema/value_regret": ["EMA: value regret", 2, "low"], "val_swa/value_regret": ["SWA: value regret", 2, "low"],
  "val_ema/mae_cp": ["EMA: MAE (cp)", 2, "low"], "val_swa/mae_cp": ["SWA: MAE (cp)", 2, "low"],
};
const label = (t) => META[t]?.[0] || t.replace("val/", "");
const digits = (t) => META[t]?.[1] ?? 4;
const better = (t) => META[t]?.[2];
const ORDER = Object.keys(META);

function MultiChart({ series, fmt }) {
  return (
    <div className="h-[300px]">
      <ResponsiveContainer>
        <LineChart margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} allowDecimals={false} allowDuplicatedCategory={false} tickLine={false} />
          <YAxis width={62} domain={["auto", "auto"]} tickFormatter={fmt} tickLine={false} axisLine={false} />
          <Tooltip contentStyle={tipStyle} labelFormatter={(x) => `epoch ${x}`} formatter={(v, name) => [fmt(v), name]} />
          <Legend wrapperStyle={{ fontSize: 12.5 }} />
          {series.map((sr) => <Line key={sr.name} data={sr.data} dataKey="y" name={sr.name} stroke={sr.color} strokeWidth={sr.width || 2}
            dot={{ r: sr.width ? 3.5 : 2.5, strokeWidth: 0, fill: sr.color }} activeDot={{ r: 5 }} isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
// metrics of the automatic evaluation per net type (for compared runs without TensorBoard data)
const EVAL_TAGS = { value: ["val/loss", "val/mae_cp", "val/sign_acc", "val/value_acc", "val/value_regret", "val/bias"],
  policy: ["val/regret_mean", "val/top1_tie_aware", "val/top1_tie5", "val/ce_hard", "val/blunder_rate", "val/confidence", "val/pred_entropy"] };

export default function TrainMetrics({ run, epochsDone = 0 }) {
  const ui = useUI();
  const { data: cat } = useCatalog("nets", 60000);
  // the epoch count is part of the key: a finished epoch asks again at once
  const { data } = useQuery({ queryKey: ["trainmetrics", run, epochsDone], queryFn: () => fetch(`/api/trainmetrics?run=${encodeURIComponent(run)}`).then((r) => r.json()),
    // no data yet (server restarting, log being read, request failed): ask again after 5 s
    enabled: !!run, refetchInterval: (q) => (q.state.data?.loading || !q.state.data?.metrics ? 5000 : 60000) });
  const M = data?.metrics || {};
  // compared runs: their own validation values from TensorBoard (same metrics as this run); the
  // automatic net evaluation (f.eval) only when a run has no TensorBoard data (e.g. on a rented
  // machine there is no automatic evaluation)
  const cmpNames = (ui.cmpRuns || []).filter((x) => x !== run);
  const cmpQ = useQueries({ queries: cmpNames.map((x) => ({ queryKey: ["trainmetrics", x],
    queryFn: () => fetch(`/api/trainmetrics?run=${encodeURIComponent(x)}`).then((r) => r.json()),
    refetchInterval: (q) => (q.state.data?.loading ? 5000 : false) })) });
  const cmpSeries = (runs, t) => runs.map((r, i) => {
    const tb = cmpQ[cmpNames.indexOf(r.run)]?.data?.metrics?.[t];
    const data = tb?.length ? tb.map((p) => ({ x: p[0], y: p[1] }))
      : EVAL_KEY[t] ? r.files.filter((f) => f.eval?.[EVAL_KEY[t]] != null).map((f) => ({ x: f.epoch, y: f.eval[EVAL_KEY[t]] })) : [];
    return { name: r.run, color: cmpColor(i), data };
  }).filter((c) => c.data.length);
  const tags = Object.keys(M).sort((a, b) => (ORDER.indexOf(a) + 1 || 99) - (ORDER.indexOf(b) + 1 || 99));
  const [sel, setSel] = useState("val/loss");
  useEffect(() => { if (tags.length && !M[sel]) setSel(tags.includes("val/loss") ? "val/loss" : tags[0]); }, [tags.join()]);
  if (!run) return null;
  const waitText = data?.loading ? "reading the TensorBoard log (up to a minute for long runs)…" : "no validation data yet (after the first epoch)";
  if (!tags.length) {
    // the running training has no finished epoch yet: still show the compared runs
    const runs = (ui.cmpRuns || []).map((x) => (cat?.nets || []).find((z) => z.run === x)).filter((r) => r && r.run !== run);
    const etags = runs.length ? EVAL_TAGS[runs[0].kind] || [] : [];
    const t = etags.includes(sel) ? sel : etags[0];
    const cmp = cmpSeries(runs, t);
    const v = Math.abs(cmp[0]?.data[0]?.y ?? 1), fmt = (x) => x.toFixed(v < 0.1 ? 5 : v < 10 ? 4 : 2);
    return (
      <Card>
        <CardTitle>Validation metrics {cmp.length > 0 && <span className="pill tone-info ml-2.5 align-middle text-[12.5px]">{label(t)}</span>}</CardTitle>
        <div className="mb-2 text-sm text-muted-foreground">{waitText}{cmp.length ? "; the compared runs are shown meanwhile, this run joins from its first epoch" : ""}</div>
        {cmp.length > 0 && <>
          <MultiChart series={cmp} fmt={fmt} />
          <div className="mt-3 flex flex-wrap gap-1.5">
            {etags.map((x) => <button key={x} onClick={() => setSel(x)} className={cn("rounded-md border px-2.5 py-1 text-[13px]", x === t ? "border-primary bg-primary/10 font-semibold" : "bg-muted text-muted-foreground hover:border-primary")}>{label(x)}</button>)}
          </div>
        </>}
      </Card>
    );
  }
  // small values (value-net loss ~0.008) need more decimals to show a change
  const adapt = (t, arr) => { const v = Math.abs(arr?.[arr.length - 1]?.[1] ?? 1); return v > 0 && v < 0.1 ? Math.max(digits(t), 6) : digits(t); };
  const pts = M[sel] || [], dg = adapt(sel, pts), b = better(sel);
  const last = pts[pts.length - 1], prev = pts[pts.length - 2];
  const best = b ? pts.reduce((a, p) => ((b === "low" ? p[1] < a[1] : p[1] > a[1]) ? p : a), pts[0]) : null;
  const delta = last && prev ? last[1] - prev[1] : null;
  const good = (x) => (b === "low" ? x < 0 : x > 0);
  return (
    <Card>
      <CardTitle>
        Validation metrics <span className="font-normal text-muted-foreground">({tags.length} per epoch{data?.loading ? ", updating…" : ""}{(ui.cmpRuns || []).length ? ` · compared with ${ui.cmpRuns.length} run${ui.cmpRuns.length === 1 ? "" : "s"} (Past training runs)` : ""})</span>
        <span className="pill tone-info ml-2.5 align-middle text-[12.5px]">{label(sel)}</span>
      </CardTitle>
      <div className="mb-3 flex flex-wrap gap-x-8 gap-y-1 text-sm">
        <span><span className="lbl text-muted-foreground">latest (epoch {last?.[0]}) </span><b className="tnum">{last?.[1].toFixed(dg)}</b>
          {delta != null && <span className={cn("tnum ml-1.5 text-xs", !b ? "text-muted-foreground" : good(delta) ? "text-good" : "text-bad")}>{delta > 0 ? "+" : ""}{delta.toFixed(dg)} vs previous</span>}</span>
        {best && <span><span className="lbl text-muted-foreground">best </span><b className="tnum">{best[1].toFixed(dg)}</b><span className="text-muted-foreground"> (epoch {best[0]})</span></span>}
        {b && <span className="text-muted-foreground">{b === "low" ? "lower is better" : "higher is better"}</span>}
      </div>
      {(() => {
        const fmt = (v) => v.toFixed(Math.min(dg, Math.abs(pts[pts.length - 1]?.[1] ?? 1) < 0.1 ? 4 : 3));
        // runs ticked under "Past training runs" (same net type, same metric) as extra lines
        const runs = (ui.cmpRuns || []).map((x) => (cat?.nets || []).find((z) => z.run === x)).filter((r) => r && r.run !== run);
        const cmp = cmpSeries(runs, sel);
        if (!cmp.length) return <>
          <LineChartBox data={pts.map((p) => ({ x: p[0], y: p[1] }))} xLabel="epoch" yFmt={fmt} tipLabel={(x) => `epoch ${x}`} />
          {runs.length > 0 && <p className="mt-1 text-xs text-muted-foreground">The compared runs have no evaluation for this metric.</p>}
        </>;
        const series = [{ name: `${run} (training)`, color: runColors()[0], width: 3, data: pts.map((p) => ({ x: p[0], y: p[1] })) }, ...cmp];
        return <MultiChart series={series} fmt={fmt} />;
      })()}
      <div className="mt-4 grid gap-1.5 [grid-template-columns:repeat(auto-fill,minmax(190px,1fr))]">
        {tags.map((t) => { const p = M[t][M[t].length - 1];
          return (
            <button key={t} onClick={() => setSel(t)} className={cn("flex items-baseline justify-between gap-2 rounded-md border px-2.5 py-1.5 text-left text-[13px] transition-colors hover:border-primary", t === sel ? "border-primary bg-primary/10" : "bg-muted")}>
              <span className="truncate text-muted-foreground">{label(t)}</span><span className="tnum font-semibold">{p?.[1].toFixed(adapt(t, M[t]))}</span>
            </button>
          ); })}
      </div>
    </Card>
  );
}
