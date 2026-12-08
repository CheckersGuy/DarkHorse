import { useState } from "react";
import { post, useLive } from "@/lib/api";
import { useUI } from "@/lib/store";
import { n, big, pct, date, dur, hours } from "@/lib/format";
import { Card, CardTitle, Stat } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Choice } from "@/components/ui/choice";
import { Bar } from "@/components/ui/progress";
import { DataTable } from "@/components/DataTable";
import { SideLayout, SideCard, Grid, KV, Pill } from "@/components/common";
import { LogButton } from "@/components/LogButton";
import { RescoreCard } from "@/components/RescoreRuns";

const pieceCols = (maxM) => [
  { accessorKey: "piece", header: "piece" },
  { accessorKey: "end", header: "finished", cell: (c) => date(c.getValue()) },
  { accessorKey: "minutes", header: "wall time", meta: { tip: "includes pauses (SPRT / tuning / games)" }, cell: (c) => dur(c.getValue()) },
  { id: "bar", header: "", enableSorting: false, meta: { className: "w-[28%] align-middle" },
    cell: (c) => <div className="h-1.5 overflow-hidden rounded-full bg-muted-foreground/15"><div className="grad h-full rounded-full" style={{ width: `${pct(c.row.original.minutes || 0, maxM)}%` }} /></div> },
  { accessorKey: "total", header: "sampled", cell: (c) => n(c.getValue()) },
  { accessorKey: "dup_pct", header: "duplicates", cell: (c) => `${c.getValue().toFixed(1)} %` },
];

export default function DataRun({ st }) {
  const ui = useUI();
  const [allPieces, setAllPieces] = useState(false);
  const [showThr, setShowThr] = useState(false);
  const thr = st.throttle || {}, total = st.total || 1;
  // counts updated every second (live event), the full status only every few seconds
  const lv = useLive();
  const liveOk = lv && lv.fresh();
  const generated = liveOk ? Math.max(st.generated, lv.generated) : st.generated;
  const rescored = liveOk ? Math.max(st.rescored, lv.rescored) : st.rescored;
  const speedNow = liveOk ? (st.phase === "rescoring" ? lv.rateRescore : lv.rateGen) : null;
  const genTarget = st.pieces_target * st.piece_size || total;
  const idle = st.state === "running" && thr.active === 0, paused = st.state === "PAUSED";
  const P = st.pieces || [];
  const last3 = P.slice(-3).filter((p) => p.minutes);
  const pieceRate = last3.length ? (last3.length * st.piece_size) / last3.reduce((a, p) => a + p.minutes, 0) : 0;
  const speed = st.phase === "rescoring" ? st.rate_rescore : st.rate_gen;
  const speed3 = st.phase === "rescoring" ? st.rate_rescore_3m : st.rate_gen_3m;
  // what the throttle is doing, as a mode name
  const mode = paused ? "Paused" : (thr.reason || "").includes("match") ? "Test mode (SPRT / tuning: engines frozen)"
    : st.engines_fixed != null ? `Fixed (${st.engines_fixed} engines)` : (thr.reason || "").includes("game") ? "Gaming mode"
    : thr.active != null && thr.max != null && thr.active < thr.max ? "Sharing the CPU (other programs)" : "Full speed";
  const fmtRate = (r) => (r == null || r <= 0 ? "–" : r >= 1e6 ? `${(r / 1e6).toFixed(2)}M` : `${Math.round(r / 1e3)}k`);
  const phase = st.phase === "generation" ? `1/2 generation, piece ${Math.min(st.pieces_done + 1, Math.max(1, st.pieces_target))} of ${st.pieces_target}`
    : st.phase === "rescoring" ? `2/2 rescoring, chunk ${st.chunks_done + 1} of ${st.chunks}` : "finished";
  const act = async (a) => {
    if (a === "pause" && !(await ui.confirm({ title: "Pause the data generation?", text: "The engines are stopped until you resume; the throttle keeps running.", confirmLabel: "Pause" }))) return;
    post("/api/datarun", { action: a });
  };
  const stateTone = paused || idle ? "warn" : st.state === "running" ? "good" : st.state === "FINISHED" ? "info" : "bad";
  const side = (
    <SideCard title="Data run"
      text={paused ? "Generation is paused by hand (CPU free)."
        : idle ? `No positions are generated right now: the throttle runs 0 of ${thr.max ?? 16} engines (${thr.reason || "CPU busy"}). It starts again by itself when the CPU is free.`
        : `Generating with ${thr.active ?? "?"} of ${thr.max ?? 16} engines. Pause frees the CPU; the throttle keeps running.`}>
      {paused ? <Button onClick={() => act("resume")}>Resume generation</Button>
        : idle ? <Button variant="outline" size="sm" onClick={() => act("pause")}>Keep it off afterwards (pause)</Button>
        : <Button variant="outline" onClick={() => act("pause")}>Pause generation</Button>}
    </SideCard>
  );
  const maxM = Math.max(1, ...P.map((p) => p.minutes || 0));
  return (
    <SideLayout side={side}>
      {(st.rescore_runs || []).map((r) => <RescoreCard key={r.name} r={r} />)}
      <Card>
        <CardTitle right={<Pill tone={stateTone} dot>{idle ? "idle" : st.state}</Pill>}>Progress</CardTitle>
        <div className="flex flex-wrap justify-between gap-3">
          <div><div className="lbl text-[13px] text-muted-foreground">generated (phase 1 of 2)</div><div className="tnum text-[30px] font-bold tracking-tight">{n(generated)}</div></div>
          <div className="text-right"><div className="lbl text-[13px] text-muted-foreground">target</div><div className="tnum text-[30px] font-bold tracking-tight">{n(st.total)}</div></div>
        </div>
        <Bar value={pct(generated, genTarget)} className="my-2.5" />
        <div className="flex flex-wrap justify-between gap-2 text-[13px] text-muted-foreground">
          <span>{pct(generated, genTarget).toFixed(1)} % · {phase}</span>
          <span>{st.unique ? `${n(st.unique)} unique after the last dedup` : `value-only, ${st.workers} workers`}</span>
        </div>
        <div className="mt-4 lbl text-[13px] text-muted-foreground">rescored (phase 2 of 2)</div>
        <div className="tnum text-[22px] font-bold">{n(rescored)}</div>
        <Bar value={pct(rescored, total)} className="my-2" />
        <div className="text-[13px] text-muted-foreground">{st.phase === "generation" ? "starts after the generation" : `${pct(rescored, total).toFixed(1)} %`}</div>
        {st.phase === "finished" && <div className="mt-3 text-sm"><span className="lbl text-muted-foreground">result</span> <b>{n(st.base_n)}</b> positions in rescore/train.children.samples</div>}
      </Card>
      <Grid>
        <Card className="transition-shadow hover:shadow-lift">
          <div className="lbl text-[13px] text-muted-foreground">speed <span className="text-xs">(positions per minute)</span></div>
          <div className="mt-2 grid grid-cols-[max-content_1fr] items-baseline gap-x-4 gap-y-1">
            <span className="lbl text-[13px] text-muted-foreground">last hour</span>
            <span className="tnum text-right text-[22px] font-bold tracking-tight">{fmtRate(speed)}</span>
            <span className="lbl text-[13px] text-muted-foreground">last 3 min</span>
            <span className="tnum text-right text-[22px] font-bold tracking-tight">{fmtRate(speed3)}</span>
            <span className="lbl text-[13px] text-muted-foreground">now (10 s)</span>
            <span className="tnum text-right text-[22px] font-bold tracking-tight">{fmtRate(speedNow)}</span>
          </div>
        </Card>
        <Stat label="generation done" value={<span className="text-[22px]">{date(st.gen_done_at)}</span>} sub={st.eta_gen_h != null ? `in ~${hours(st.eta_gen_h)} of running time` : "no estimate (no progress in the last hour)"} />
        <Stat label="run finished" value={<span className="text-[22px]">{date(st.finish_at)}</span>} sub={st.eta_rescore_h != null ? `incl. dedup + rescoring ~${hours(st.eta_rescore_h)}` : "no estimate (no progress in the last hour)"} />
        <Stat label={<span className="flex items-center justify-between gap-2">engines active
            {st.engines_fixed != null && <Pill tone="warn">fixed</Pill>}</span>}
          value={<>{thr.active ?? "–"}<span className="text-base font-semibold text-muted-foreground"> / {thr.max ?? st.workers}</span></>}
          sub={<span className="flex items-baseline gap-2"><span className="lbl">mode</span><span className="font-semibold text-foreground">{mode}</span></span>}>
          <Bar value={pct(thr.active || 0, thr.max || st.workers)} className="mt-2" thin />
          <div className="mt-3 flex flex-col gap-1.5 text-[13px] text-muted-foreground">
            <span className="lbl">engines</span>
            <Choice size="sm" className="h-auto" value={st.engines_fixed ?? "auto"}
              onChange={(x) => post("/api/datarun/engines", { count: x === "auto" ? null : +x })}
              options={[{ value: "auto", label: "auto" }, ...[2, 4, 6, 8, 10, 12, 14, 16].filter((k) => k <= (thr.max || 16)).map((k) => ({ value: k, label: `${k}` }))]} />
          </div>
        </Stat>
      </Grid>
      <Card>
        <CardTitle right={thr.events?.length ? <Button size="sm" variant="ghost" onClick={() => setShowThr(!showThr)}>{showThr ? "hide" : "recent throttle changes"}</Button> : null}>Machine & throttle</CardTitle>
        <KV rows={[["Windows CPU", `${thr.windows ?? "–"} %`], ["WSL CPU", `${thr.wsl ?? "–"} %`], ["other programs", `${thr.other ?? "–"} %`],
                   ["GPU 3D (games)", `${thr.gpu3d ?? "–"} %`], ["engines", `${thr.active ?? "–"} of ${thr.max ?? "–"} running${thr.reason ? ` (${thr.reason})` : ""}`],
                   ["logs", <>pipeline.log<LogButton path={st.log} /><span className="ml-4" />throttle.log<LogButton path={(st.log || "").replace(/pipeline\.log$/, "throttle.log")} /></>]]} />
        {showThr && <pre className="log mt-3">{thr.events.join("\n")}</pre>}
      </Card>
      {P.length > 0 && (
        <Card>
          <CardTitle right={P.length > 10 && <Button size="sm" variant="outline" onClick={() => setAllPieces(!allPieces)}>{allPieces ? "show the last 10" : `show all ${P.length}`}</Button>}>
            Finished pieces <span className="font-normal text-muted-foreground">({P.length} of {st.pieces_target}, {n(st.piece_size)} positions each)</span>
          </CardTitle>
          <p className="-mt-1.5 mb-3 text-[13px] text-muted-foreground">Duplicates = positions dropped by the dedup filter during generation (overall {pct(P.reduce((a, p) => a + p.skipped, 0), P.reduce((a, p) => a + p.total, 0)).toFixed(1)} %).</p>
          <DataTable data={P} columns={pieceCols(maxM)} initialSort={[{ id: "piece", desc: true }]} limit={allPieces ? 0 : 10} />
        </Card>
      )}
      {(st.segments || []).length > 0 && (
        <Card><CardTitle>Extensions</CardTitle>
          <KV rows={st.segments.map((g) => [g.name, <>+{n(g.add)} positions <Pill tone={g.state === "running" ? "good" : g.state === "merged" ? "none" : "info"}>{g.state}</Pill></>])} />
        </Card>
      )}
    </SideLayout>
  );
}
