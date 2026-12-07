import { useState } from "react";
import { Choice } from "@/components/ui/choice";
import { ArrowDown, ArrowUp, Clock, Copy, Pencil, X, Square, RotateCcw, Pause, Play, Trash2 } from "lucide-react";
import { post } from "@/lib/api";
import { useUI } from "@/lib/store";
import { n, date, signed, shortOpt, KIND_LABEL } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/tooltip";
import { Pill, ResultPill, Chips } from "@/components/common";
import { timeline } from "@/lib/timeline";
import { PurposeButton, ExplainButton } from "@/components/ClaudePanel";
import { fromJob as sprtFrom } from "@/forms/SprtForm";
import { fromJob as spsaFrom } from "@/forms/SpsaForm";
import { fromJob as trainFrom } from "@/forms/TrainForm";

const FROM = { sprt: sprtFrom, spsa: spsaFrom, train: trainFrom };

const STATE_TONE = { running: "good", queued: "info", done: "none", cancelled: "none" };

// network architecture of a training: L1 x2 -> L2 -> L3 -> outputs, bucket scheme
// (L2 = L3 = 32 in Experimental.py; value 1 output, policy 128)
const SCHEME = { 128: "B: central squares", 1: "A: no buckets", 12: "C: piece count", 32: "D: piece bands × kings", 36: "E: piece count × material",
  2561: "F: central squares × phase", 2562: "G: central squares × kings", 512: "I: central squares × 4 piece bands" };
const COUNT = { 2561: 256, 2562: 256 };   // scheme ID -> bucket count (the others: the ID)
function archText(j) {
  const id = j.buckets || 128, nb = COUNT[id] || id, out = j.net === "policy" ? 128 : 1;
  return `${j.net} net ${j.l1}×2 → 32 → 32 → ${out} · ${nb} bucket${nb === 1 ? "" : "s"} (${SCHEME[id] || "custom"})`;
}

function settings(j) {
  if (j.kind === "eval") return `policy eval · ${j.path.split("/").pop()}`;
  if (j.kind === "suite") return <>{j.suite} · {j.budgets}<div className="mt-1"><Chips items={j.options || []} /></div></>;
  if (j.kind === "build") return "build 3 engines + bench";
  if (j.kind === "remove") return <>Claude removes {(j.names || []).join(", ") || "the switch"} (H0 of {(j.sprt_log || j.name || "").split("/").pop().replace(/\.log$/, "")}); you review the diff</>;
  if (j.kind === "merge") return <>merge the tested values into the engine, bench check{j.changes?.length ? `: ${j.changes.map((c) => c.name).join(", ")}` : ""}</>;
  if (j.kind === "train") return <><span className="font-semibold">{archText(j)}</span><br />{j.epochs} epochs · lr {j.lr} {j.schedule}{j.resume ? " · resume" : ""}<div className="text-muted-foreground"><span className="whitespace-nowrap">{(j.train || "").split("/").pop()}</span>{j.train_limit ? ` · first ${n(j.train_limit)} positions` : ""}{j.extra?.length ? <div>{j.extra.join(" ")}</div> : null}</div>
    {j.then_sprt && <div className="mt-0.5 text-xs font-semibold text-primary">then: SPRT of the best epoch [{j.then_sprt.elo0}, {j.then_sprt.elo1}]{j.then_note ? <span className="block font-normal text-muted-foreground">{j.then_note}</span> : null}</div>}</>;
  if (j.kind === "spsa") return <>{n(j.iterations)} iterations · {j.time} ms · {j.book}{j.engine_tb === "on" ? " · engines with tablebase" : ""}{j.only?.length ? <div className="text-muted-foreground">only {j.only.join(", ")}</div> : null}</>;
  const lim = j.mode === "nodes" ? `${n(j.nodes)} nodes` : `${j.time} ms`;
  if (j.from_spsa) return <>{lim} [{j.elo0}, {j.elo1}] {j.book}<div className="text-muted-foreground">engine 1: tuned values of {j.spsa_name}{j.resolved ? ` (${j.tuned_count} parameters, iteration ${n(j.spsa_k)})` : ", filled in when the run has finished"}</div></>;
  return <>{lim} [{j.elo0}, {j.elo1}] {j.book}{j.engine_tb === "on" ? " · engines with tablebase" : ""}<div className="mt-1"><Chips items={(j.opts1 || []).filter((o) => !o.startsWith("nodes="))} max={4} /></div></>;
}


export default function QueueTab({ st }) {
  const ui = useUI();
  const c = st.control, q = (c.queue || []).slice().reverse();
  const stop = async (j) => { if (await ui.confirm({ title: `Stop ${j.name}?`, text: "This stops the job and its engines.", danger: true, confirmLabel: "Stop" })) post("/api/stop", { pid: j.pid }); };
  const edit = (j, isEdit) => { const p = FROM[j.kind](j); if (!isEdit) p.name = `${j.name}_2`; ui.openForm(j.kind, p, isEdit ? j.id : null); };
  const tl = timeline(st);
  // resume only for the newest job of a run that has a checkpoint and is not finished
  // (epochs left or paused inside an epoch), and nothing of that run waiting or running
  // the server's rule (can_resume): checkpoint, not finished, nothing of the run queued or running;
  // the button sits on the newest entry of the run
  const canResume = (j) => {
    if (j.kind !== "train" || j.state !== "done" || !(c.can_resume || {})[j.name]) return false;
    const same = (c.queue || []).filter((x) => x.kind === "train" && x.name === j.name);
    return same.reduce((a, x) => ((x.created || 0) > (a.created || 0) ? x : a), j).id === j.id;
  };
  const [view, setViewRaw] = useState(() => { try { return localStorage.getItem("dh-queue-view") || "lanes"; } catch { return "lanes"; } });
  const setView = (x) => { setViewRaw(x); try { localStorage.setItem("dh-queue-view", x); } catch {} };
  return (
    <div className="flex flex-col gap-[18px]">
    <Card>
      <CardTitle right={<span className="flex gap-1.5">
        <Button size="sm" variant={c.paused ? "default" : "outline"} onClick={() => post("/api/queue/pause", { paused: !c.paused })}>{c.paused ? <><Play /> resume queue</> : <><Pause /> pause queue</>}</Button>
        <Tip content="removes finished, failed and cancelled jobs; trainings that can still be resumed stay until they are resumed or finished">
          <Button size="sm" variant="outline" onClick={() => post("/api/queue/clear", {})}><Trash2 /> clear finished</Button></Tip>
      </span>}>Queue</CardTitle>
      {c.paused && <p className="mb-3 text-sm text-warn">Queue paused: running jobs continue, no new job starts.</p>}
      <div className="-mt-1.5 flex flex-wrap items-center justify-between gap-3">
        <p className="text-[13px] text-muted-foreground">Finished jobs leave the queue after 24 hours; past SPRTs, tuning and training runs are listed on their tabs.</p>
        <Choice size="sm" value={view} onChange={setView} options={[{ value: "lanes", label: "by lane" }, { value: "list", label: "one list" }]} />
      </div>
      {view === "list" && <div className="mt-3" />}
      {view === "lanes" ? null : <FilteredTable q={q} tl={tl} stop={stop} edit={edit} canResume={canResume} emptyText="empty" />}
    </Card>
    {view === "lanes" && LANES.map(([key, title, sub, kinds]) => {
      const jobs = laneJobs(q, kinds);
      const running = jobs.filter((j) => j.state === "running").length, waiting = jobs.filter((j) => j.state === "queued").length;
      return (
        <Card key={key}>
          <CardTitle right={<span className="flex gap-1.5">{running > 0 && <Pill tone="good" dot>{running} running</Pill>}{waiting > 0 && <Pill tone="info">{waiting} waiting</Pill>}</span>}>
            {title}<span className="ml-2 text-[13px] font-normal text-muted-foreground">{sub}</span>
          </CardTitle>
          <FilteredTable q={jobs} tl={tl} stop={stop} edit={edit} canResume={canResume} emptyText="nothing queued in this lane" />
        </Card>
      );
    })}
    </div>
  );
}

const IconBtn = ({ tip, onClick, children, danger }) => <Tip content={tip}><Button size="icon" variant={danger ? "danger" : "ghost"} className="h-7 w-7" onClick={onClick}>{children}</Button></Tip>;

function QueueTable({ q, tl, stop, edit, canResume, emptyText = "empty" }) {
  const ui = useUI();
  return (
    !q.length ? <div className="text-sm text-muted-foreground">{emptyText}</div> : (
        <div className="overflow-x-auto rounded-lg border">
          <table className="w-full border-separate border-spacing-0 text-[13.5px] tnum">
            <thead><tr>{["job", "state", "settings", "queued", "start", "end", "result", ""].map((h, i) => <th key={i} className={`whitespace-nowrap border-b bg-muted px-2.5 py-2 text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground ${i === 2 ? "text-left" : i === 0 ? "text-left" : "text-right"} ${i === 3 ? "hidden lg:table-cell" : ""}`}>{h}</th>)}</tr></thead>
            <tbody>
              {q.map((j) => (
                <tr key={j.id} className="hover:bg-primary/[.04]">
                  <td className="border-b px-2.5 py-2 align-top"><div className="text-xs font-semibold uppercase text-muted-foreground">{KIND_LABEL[j.kind]}</div><b>{j.name}</b>
                    {j.git && <div className="text-xs text-muted-foreground" title={(j.git.changed || []).join("\n")}>{j.git.commit}{j.git.dirty ? " + uncommitted changes" : ""}</div>}</td>
                  <td className="border-b px-2.5 py-2 text-right align-top">
                    {j.state === "queued" && j.not_before * 1000 > Date.now()
                      ? <Pill tone="info"><Clock className="h-3 w-3" /> scheduled</Pill>
                      : <Pill tone={STATE_TONE[j.state]}>{j.state}</Pill>}
                    {j.state === "queued" && j.from_spsa && !j.resolved && <div className="text-xs text-muted-foreground">waits for {j.spsa_name}</div>}
                    {j.note && <div className="text-xs text-muted-foreground">{j.note}</div>}</td>
                  <td className="min-w-[230px] max-w-[340px] whitespace-normal border-b px-2.5 py-2 text-left align-top [overflow-wrap:break-word]">{settings(j)}</td>
                  <td className="hidden whitespace-normal border-b px-2.5 py-2 text-right align-top lg:table-cell"><span className="inline-block max-w-[70px]">{date(j.created)}</span></td>
                  <td className="whitespace-normal border-b px-2.5 py-2 text-right align-top [&>*]:max-w-[78px] [&>span]:inline-block">
                    {j.state !== "queued" ? date(j.started)
                      : tl[j.id]?.planned ? <span className="font-semibold text-primary">{date(j.not_before)}</span>
                      : tl[j.id]?.start ? <Tip content="expected: after the jobs ahead of it in its lane"><span className="cursor-help text-muted-foreground">~{date(tl[j.id].start)}</span></Tip>
                      : <span className="text-muted-foreground">{j.not_before ? date(j.not_before) : "after the running job"}</span>}</td>
                  <td className="whitespace-normal border-b px-2.5 py-2 text-right align-top [&>*]:max-w-[78px] [&>span]:inline-block">
                    {j.ended ? date(j.ended)
                      : tl[j.id]?.end ? <Tip content="estimate from the current speed"><span className="cursor-help text-muted-foreground">~{date(tl[j.id].end)}</span></Tip>
                      : <span className="text-muted-foreground">{j.kind === "sprt" && j.state === "running" ? "open (SPRT)" : "–"}</span>}</td>
                  <td className="max-w-[260px] border-b px-2.5 py-2 text-right align-top"><ResultPill job={j} />
                    {j.final && <div className="text-xs text-muted-foreground">{signed(j.final.elo)} ± {j.final.err.toFixed(1)} · {n(j.final.games)} games</div>}</td>
                  <td className="border-b px-2 py-2 text-right align-top"><div className="ml-auto flex max-w-[110px] flex-wrap justify-end gap-0.5">
                    {j.state === "queued" && <>
                      <IconBtn tip="move up" onClick={() => post("/api/queue/move", { id: j.id, dir: "up" }, { quiet: true })}><ArrowUp /></IconBtn>
                      <IconBtn tip="move down" onClick={() => post("/api/queue/move", { id: j.id, dir: "down" }, { quiet: true })}><ArrowDown /></IconBtn>
                      {FROM[j.kind] && <IconBtn tip="edit" onClick={() => edit(j, true)}><Pencil /></IconBtn>}
                      <IconBtn tip="cancel" onClick={() => post("/api/queue/cancel", { id: j.id }, { quiet: true })}><X /></IconBtn>
                    </>}
                    {j.state === "running" && <IconBtn tip="stop" danger onClick={() => stop(j)}><Square /></IconBtn>}
                    {canResume?.(j) && <IconBtn tip="resume (queue with --resume)" onClick={() => post("/api/queue/resume", { name: j.name })}><RotateCcw /></IconBtn>}
                    {FROM[j.kind] && <IconBtn tip="duplicate" onClick={() => edit(j, false)}><Copy /></IconBtn>}
                    <PurposeButton job={j} onOpen={ui.openPurpose} />
                    {j.kind === "remove" && /^review ready/.test(j.result || "") && <Button size="sm" className="h-7 px-2.5" onClick={() => ui.openRemoval(j.id)}>review</Button>}
                    {j.state === "done" && /^(failed|not merged|BUILD FAILED|bench MISMATCH|stopped|review ready, warning)/.test(j.result || "") && <ExplainButton job={j} onOpen={ui.openExplain} />}
                  </div></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )
  );
}

// state filter (tiles with counts): scheduled = waiting with a start time in the future
const FILTERS = [["all", "all"], ["running", "running"], ["queued", "waiting"], ["scheduled", "scheduled"], ["done", "done"], ["cancelled", "cancelled"]];
const isScheduled = (j) => j.state === "queued" && (j.not_before || 0) * 1000 > Date.now();
const matches = (j, f) => f === "all" || (f === "scheduled" ? isScheduled(j) : j.state === f);
function FilteredTable({ q, emptyText, ...rest }) {
  const [f, setF] = useState("all");
  const opts = FILTERS.map(([k, l]) => ({ k, l, n: q.filter((j) => matches(j, k)).length })).filter((o) => o.k === "all" || o.n > 0);
  const cur = opts.some((o) => o.k === f) ? f : "all";
  return (
    <>
      {q.length > 0 && opts.length > 2 && <Choice size="sm" className="mb-3" value={cur} onChange={setF}
        options={opts.map((o) => ({ value: o.k, label: `${o.l} (${o.n})` }))} />}
      <QueueTable q={q.filter((j) => matches(j, cur))} emptyText={cur === "all" ? emptyText : `no ${FILTERS.find(([k]) => k === cur)[1]} jobs`} {...rest} />
    </>
  );
}

// lanes run in parallel; each has its own box
const LANES = [
  ["match", "SPRT & tuning", "CPU: one SPRT or tuning run at a time", ["sprt", "spsa"]],
  ["gpu", "Training", "GPU: one training run at a time, in parallel to SPRT and tuning", ["train"]],
  ["tools", "Tools", "build & bench, net evaluation, test suite", null],
];
const laneJobs = (q, kinds) => q.filter((j) => (kinds ? kinds.includes(j.kind) : !["sprt", "spsa", "train"].includes(j.kind)));
