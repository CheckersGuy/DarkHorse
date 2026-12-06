import { toast } from "sonner";
import { useEffect, useState } from "react";
import { Link2 } from "lucide-react";
import { post } from "@/lib/api";
import { date } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { FormGrid, Field, TextF, NumF, SelF, startAtToEpoch, StartAt, buildOptions } from "./FormKit";

export const PRESETS = {
  normal: { label: "normal [0, 3], 20 ms", mode: "time", time: 20, elo0: 0, elo1: 3 },
  nonreg: { label: "non-regression [−3, 1], 20 ms", mode: "time", time: 20, elo0: -3, elo1: 1 },
  stage2: { label: "stage 2 [0, 2], 20 ms", mode: "time", time: 20, elo0: 0, elo1: 2 },
  nodes: { label: "value net [0, 3], 6000 nodes", mode: "nodes", nodes: 6000, elo0: 0, elo1: 3 },
};
const DEF = { name: "", binary: "MainEngine-avx512", mode: "time", time: 20, nodes: 6000, elo0: 0, elo1: 3, threads: 14, book: "mixed_40_100.book", start_at: "", opts1: "", opts2: "", engine_tb: "on", from_spsa: "", spsa_name: "", spsa_done: false };
const presetOf = (v) => Object.keys(PRESETS).find((k) => Object.entries(PRESETS[k]).every(([f, x]) => f === "label" || String(v[f]) === String(x))) || "custom";

export function fromJob(j) {
  const strip = (a) => (a || []).filter((o) => !o.startsWith("nodes=")).join(" ");
  return { ...DEF, ...j, opts1: strip(j.opts1), opts2: strip(j.opts2), from_spsa: j.from_spsa ? j.from_spsa.split("/").pop() : "", start_at: "" };
}

export default function SprtForm({ c, st, prefill, editId, nonce, onDone }) {
  const [v, set] = useState(DEF);
  useEffect(() => { set({ ...DEF, ...(prefill || {}) }); }, [nonce]);
  const preset = presetOf(v);
  const submit = async (e) => {
    e.preventDefault();
    try { startAtToEpoch(v.start_at); } catch (err) { return toast.error(err.message); }
    const d = { ...v, not_before: startAtToEpoch(v.start_at), replace: editId || undefined };
    if ((await post("/api/queue/sprt", d)).ok) onDone();
  };
  return (
    <Card>
      <CardTitle>{editId ? "Edit SPRT" : "New SPRT"}</CardTitle>
      <p className="-mt-2 mb-4 text-[13px] text-muted-foreground">Goes to the queue; it starts when no other SPRT or tuning run is using the CPU.</p>
      {v.from_spsa && (
        <div className="mb-4 flex gap-2.5 rounded-lg border border-primary/25 bg-primary/10 px-3.5 py-2.5 text-[13px]">
          <Link2 className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
          <div><b>Linked to the tuning run {v.spsa_name}.</b> Engine 1 plays with its tuned values (rounded) against the defaults, using the run's own engine copy.{" "}
            {v.spsa_done ? "The run has finished: the SPRT starts as soon as the CPU is free." : "The SPRT waits until the run has completed all its iterations; if the run ends early, the SPRT is cancelled."}{" "}
            <button type="button" className="font-semibold text-primary hover:underline" onClick={() => set({ ...v, from_spsa: "" })}>remove link</button></div>
        </div>
      )}
      <form onSubmit={submit}>
        <FormGrid>
          <Field label="name"><TextF v={v} set={set} k="name" required pattern="[A-Za-z0-9_]{1,40}" placeholder="e.g. qsblend420" /></Field>
          <Field label="engine build" hidden={!!v.from_spsa}><SelF v={v} set={set} k="binary" options={buildOptions(c)} /></Field>
          <Field label="preset" wide><SelF v={{ p: preset }} set={() => {}} k="p" options={[...Object.entries(PRESETS).map(([k, p]) => ({ value: k, label: p.label })), ...(preset === "custom" ? [{ value: "custom", label: "custom" }] : [])]}
            onPick={(k) => { if (PRESETS[k]) { const { label, ...f } = PRESETS[k]; set({ ...v, ...f }); } }} /></Field>
          <Field label="limit"><SelF v={v} set={set} k="mode" options={[{ value: "time", label: "time per move" }, { value: "nodes", label: "nodes per move" }]} /></Field>
          {v.mode === "time" ? <Field label="ms per move"><NumF v={v} set={set} k="time" min={1} /></Field> : <Field label="nodes per move"><NumF v={v} set={set} k="nodes" min={100} /></Field>}
          <Field label="elo0"><NumF v={v} set={set} k="elo0" step="0.5" /></Field>
          <Field label="elo1"><NumF v={v} set={set} k="elo1" step="0.5" /></Field>
          <Field label="parallel games"><NumF v={v} set={set} k="threads" min={1} /></Field>
          <Field label="book" wide><SelF v={v} set={set} k="book" size="sm" options={(c.books || []).map((b) => ({ value: b, label: b.replace(".book", "") }))} /></Field>
          <Field label="engine 1 options" wide><TextF v={v} set={set} k="opts1" placeholder={v.from_spsa ? "optional extra options on top of the tuned values" : "the change under test, e.g. SE_MARGIN_X16=16 FORCING_LMP=1"} /></Field>
          <Field label="engine 2 options" wide><TextF v={v} set={set} k="opts2" placeholder="usually empty = defaults" /></Field>
          <Field label="engine tablebase" wide><SelF v={v} set={set} k="engine_tb" size="sm" options={[{ value: "on", label: "both engines search with the 8-piece database (standard)" }, { value: "off", label: "off: engines without database search" }]} /></Field>
          <Field label="start at" wide><StartAt v={v} set={set} st={st} kind="sprt" /></Field>
        </FormGrid>
        <div className="mt-5 flex items-center justify-between gap-3">
          <span className="text-xs text-muted-foreground">{(c.binaries || []).map((b) => `${b.name}: built ${date(b.mtime)}`).join(" · ")}</span>
          <Button type="submit">{editId ? "Save changes" : "Add to queue"}</Button>
        </div>
      </form>
    </Card>
  );
}
