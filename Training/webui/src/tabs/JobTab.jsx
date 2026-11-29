import { useState } from "react";
import { ArrowLeft, Clock, Plus } from "lucide-react";
import { post, useCatalog } from "@/lib/api";
import { useUI } from "@/lib/store";
import { cn } from "@/lib/utils";
import { n, date, signed, boundsName } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { SideLayout, SideCard, Dot, Pill, ResultPill } from "@/components/common";
import { SprtView, SpsaView, TrainView } from "./views";
import SprtForm from "@/forms/SprtForm";
import { PastSprts, PastTunings, PastTrainings } from "./Past";
import SpsaForm from "@/forms/SpsaForm";
import TrainForm from "@/forms/TrainForm";

const WORD = { sprt: "SPRT", spsa: "tuning run", train: "training run" };
const VIEW = { sprt: SprtView, spsa: SpsaView, train: TrainView };
const FORM = { sprt: SprtForm, spsa: SpsaForm, train: TrainForm };

// waiting jobs of this kind: when and why they start
function Waiting({ st, kind }) {
  const q = (st.control.queue || []).filter((x) => x.kind === kind && x.state === "queued");
  if (!q.length) return null;
  const laneBusy = kind === "train" ? st.control.gpu_busy : st.control.busy;
  const why = (j) => {
    if (st.control.paused) return "the queue is paused";
    if (j.not_before && j.not_before * 1000 > Date.now()) return `starts at ${date(j.not_before)}`;
    if (j.from_spsa && !j.resolved) return `waits for the tuning run ${j.spsa_name}`;
    if (laneBusy) return kind === "train" ? "waits for the running training" : "waits for the running SPRT / tuning run";
    return "starts in a few seconds";
  };
  return (
    <div className="rounded-xl border border-primary/30 bg-primary/10 p-4 shadow-card">
      <div className="mb-2 flex items-center gap-2 font-bold"><Clock className="h-4 w-4 text-primary" />{q.length} {WORD[kind]}{q.length === 1 ? "" : "s"} waiting in the queue</div>
      <div className="flex flex-col gap-1.5">
        {q.map((j) => (
          <div key={j.id} className="flex flex-wrap items-baseline gap-x-3 text-sm">
            <b>{j.name}</b><span className="text-muted-foreground">{why(j)}</span>
          </div>
        ))}
      </div>
      <a href="#queue" className="mt-2 inline-block text-[13px] font-semibold text-primary hover:underline">open the queue →</a>
    </div>
  );
}

function NoneRunning({ kind }) {
  return <Card><CardTitle>No {WORD[kind]} running</CardTitle></Card>;
}

function JobControl({ st, j }) {
  const ui = useUI();
  if (!j) return null;
  const stop = async () => {
    const what = { sprt: "the match tool and its engines", spsa: "the tuning run and its current match", train: "the training (the last finished epoch is saved; resume continues from it)" }[j.kind];
    if (await ui.confirm({ title: `Stop ${j.name}?`, text: `This stops ${what}.`, danger: true, confirmLabel: "Stop" })) post("/api/stop", { pid: j.pid });
  };
  const out = [];
  if (j.running) out.push(<SideCard key="stop" title={j.name} text="Stops the job; the queue then starts the next job of this lane."><Button variant="danger" onClick={stop}>Stop {j.name}</Button></SideCard>);
  if (j.kind === "spsa") {
    const stf = (j.state || "").split("/").pop(), done = !j.running && j.finished;
    const linked = (st.control.queue || []).filter((x) => x.kind === "sprt" && x.from_spsa?.endsWith("/" + stf) && x.state === "queued");
    out.push(
      <SideCard key="verify" title="Verify" text={<>{j.running ? "Queue an SPRT of the tuned values against the defaults; it starts automatically when this run has finished." : "SPRT of the tuned values against the defaults."}
        {linked.length ? <><br />Waiting: {linked.map((x) => x.name).join(", ")}</> : null}</>}>
        <Button variant="outline" onClick={() => ui.openForm("sprt", { name: j.name.replace(/[^A-Za-z0-9_]/g, "_").slice(0, 32) + "_verify", from_spsa: stf, spsa_name: j.name, spsa_done: done })}>Create SPRT from this run</Button>
      </SideCard>);
  }
  if (j.kind === "train" && !j.running)
    out.push(<SideCard key="res" title={j.name} text="Training ended. Resume queues it again with --resume."><Button onClick={() => post("/api/queue/resume", { pid: j.pid })}>Resume training</Button></SideCard>);
  return out;
}

export default function JobTab({ st, kind }) {
  const ui = useUI();
  const f = ui.forms[kind] || {};
  const jobs = (st.jobs || []).filter((x) => x.kind === kind);
  const [selId, setSel] = useState(null);
  const j = jobs.find((x) => x.id === selId) || jobs[0];
  const Form = FORM[kind], View = VIEW[kind];
  const side = f.open ? (
    <SideCard title={`${f.editId ? "Edit" : "New"} ${WORD[kind]}`} text="Fill in the options on the right and add it to the queue.">
      <Button variant="outline" onClick={() => ui.closeForm(kind)}><ArrowLeft /> Back to the overview</Button>
    </SideCard>
  ) : (
    <>
      <Card className="p-3"><Button size="lg" className="w-full" onClick={() => ui.openForm(kind)}><Plus /> Create new {WORD[kind]}</Button></Card>
      <JobControl st={st} j={j} />
    </>
  );
  return (
    <div className="flex flex-col gap-[18px]">
    <SideLayout side={side}>
      {f.open ? <Form c={st.control} st={st} prefill={f.prefill} editId={f.editId} nonce={f.nonce} onDone={() => ui.closeForm(kind)} />
        : (
          <>
            {jobs.length > 1 && (
              <div className="flex flex-wrap gap-1.5">
                {jobs.map((x) => (
                  <button key={x.id} onClick={() => setSel(x.id)} className={cn("inline-flex items-center gap-2 rounded-full border bg-card px-3 py-1.5 text-[13px] font-semibold text-muted-foreground", x === j && "border-primary bg-primary/10 text-foreground")}>
                    <Dot live={x.running} />{x.name}
                  </button>
                ))}
              </div>
            )}
            <Waiting st={st} kind={kind} />
            {j ? <View j={j} /> : <NoneRunning kind={kind} />}
          </>
        )}
    </SideLayout>
    {!f.open && (kind === "sprt" ? <PastSprts /> : kind === "spsa" ? <PastTunings /> : <PastTrainings />)}
    </div>
  );
}
