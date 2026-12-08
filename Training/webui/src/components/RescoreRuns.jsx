// rescoring runs of cloud_rescore.sh (Training/rescore_runs.json), e.g. the 10k relabelling: progress, speed, ETA
import { n, pct, date, hours } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Bar } from "@/components/ui/progress";
import { KV, Pill } from "@/components/common";
import { LogButton } from "@/components/LogButton";

const TONE = { running: "good", merging: "good", waiting: "warn", finished: "info", stopped: "bad", "not started": "none" };
const fmtRate = (r) => (r == null || r <= 0 ? "–" : r >= 1e6 ? `${(r / 1e6).toFixed(2)}M` : `${Math.round(r / 1e3)}k`);

export const stateLabel = (r) => (r.state === "running" ? `chunk ${Math.min(r.chunks_done + 1, r.chunks || 1)} of ${r.chunks || "?"}` : r.state);

export function RescoreCard({ r }) {
  const total = r.total || 1;
  return (
    <Card>
      <CardTitle right={<Pill tone={TONE[r.state] || "none"} dot={r.state === "running"}>{stateLabel(r)}</Pill>}>{r.title}</CardTitle>
      {r.note && <p className="-mt-1.5 mb-3 text-[13px] text-muted-foreground">{r.note}</p>}
      <div className="flex flex-wrap justify-between gap-3">
        <div><div className="lbl text-[13px] text-muted-foreground">rescored</div><div className="tnum text-[30px] font-bold tracking-tight">{n(r.done)}</div></div>
        <div className="text-right"><div className="lbl text-[13px] text-muted-foreground">target</div><div className="tnum text-[30px] font-bold tracking-tight">{n(r.total)}</div></div>
      </div>
      <Bar value={pct(r.done, total)} className="my-2.5" />
      <div className="mb-3 text-[13px] text-muted-foreground">{pct(r.done, total).toFixed(1)} % · {r.chunks_done} of {r.chunks || "?"} chunks done</div>
      <KV rows={[
        ["speed (last hour)", r.rate ? `${fmtRate(r.rate)} positions per minute` : "–"],
        ["finished", r.finish_at ? <>{date(r.finish_at)} <span className="text-muted-foreground">(in ~{hours(r.eta_h)})</span></> : r.state === "finished" ? `done: ${n(r.result)} positions in train.children.samples` : "no estimate yet"],
        ...(r.state === "waiting" && r.waiting_for ? [["waiting", r.waiting_for.replace(/^\S+ \S+ /, "")]] : []),
        ["log", <>cloud_rescore.log<LogButton path={r.log} /></>],
      ]} />
      {r.log_tail?.length > 0 && <pre className="log mt-3">{r.log_tail.join("\n")}</pre>}
    </Card>
  );
}

