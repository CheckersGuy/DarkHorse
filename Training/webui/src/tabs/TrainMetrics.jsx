import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { cn } from "@/lib/utils";
import { Card, CardTitle } from "@/components/ui/card";
import { LineChartBox } from "@/components/charts";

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
};
const label = (t) => META[t]?.[0] || t.replace("val/", "");
const digits = (t) => META[t]?.[1] ?? 4;
const better = (t) => META[t]?.[2];
const ORDER = Object.keys(META);

export default function TrainMetrics({ run }) {
  const { data } = useQuery({ queryKey: ["trainmetrics", run], queryFn: () => fetch(`/api/trainmetrics?run=${encodeURIComponent(run)}`).then((r) => r.json()),
    enabled: !!run, refetchInterval: (q) => (q.state.data?.loading ? 5000 : 60000) });
  const M = data?.metrics || {};
  const tags = Object.keys(M).sort((a, b) => (ORDER.indexOf(a) + 1 || 99) - (ORDER.indexOf(b) + 1 || 99));
  const [sel, setSel] = useState("val/loss");
  useEffect(() => { if (tags.length && !M[sel]) setSel(tags.includes("val/loss") ? "val/loss" : tags[0]); }, [tags.join()]);
  if (!run) return null;
  if (!tags.length) return <Card><CardTitle>Validation metrics</CardTitle><div className="text-sm text-muted-foreground">{data?.loading ? "reading the TensorBoard log (up to a minute for long runs)…" : "no validation data yet (after the first epoch)"}</div></Card>;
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
        Validation metrics <span className="font-normal text-muted-foreground">({tags.length} per epoch{data?.loading ? ", updating…" : ""})</span>
        <span className="pill tone-info ml-2.5 align-middle text-[12.5px]">{label(sel)}</span>
      </CardTitle>
      <div className="mb-3 flex flex-wrap gap-x-8 gap-y-1 text-sm">
        <span><span className="lbl text-muted-foreground">latest (epoch {last?.[0]}) </span><b className="tnum">{last?.[1].toFixed(dg)}</b>
          {delta != null && <span className={cn("tnum ml-1.5 text-xs", !b ? "text-muted-foreground" : good(delta) ? "text-good" : "text-bad")}>{delta > 0 ? "+" : ""}{delta.toFixed(dg)} vs previous</span>}</span>
        {best && <span><span className="lbl text-muted-foreground">best </span><b className="tnum">{best[1].toFixed(dg)}</b><span className="text-muted-foreground"> (epoch {best[0]})</span></span>}
        {b && <span className="text-muted-foreground">{b === "low" ? "lower is better" : "higher is better"}</span>}
      </div>
      <LineChartBox data={pts.map((p) => ({ x: p[0], y: p[1] }))} xLabel="epoch" yFmt={(v) => v.toFixed(Math.min(dg, Math.abs(pts[pts.length - 1]?.[1] ?? 1) < 0.1 ? 4 : 3))} />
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
