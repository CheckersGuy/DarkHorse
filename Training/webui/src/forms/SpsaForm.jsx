import { toast } from "sonner";
import { useEffect, useMemo, useState } from "react";
import { post } from "@/lib/api";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Checkbox } from "@/components/ui/checkbox";
import { Lightbulb, RotateCcw } from "lucide-react";
import { FormGrid, Field, TextF, NumF, SelF, startAtToEpoch, StartAt, buildOptions } from "./FormKit";

const DEF = { name: "", binary: "MainEngine-avx512", iterations: 3000, time: 10, threads: 14, book: "mixed_40_100.book", start_from: "", start_at: "", extra: "", engine_tb: "on" };
export const fromJob = (j) => ({ ...DEF, ...j, extra: (j.extra || []).join(" "), only: j.only || [], start_at: "" });

export default function SpsaForm({ c, st, prefill, editId, nonce, onDone }) {
  const params = useMemo(() => (c.spsa_params || []).filter((p) => p.c_end > 0), [c.spsa_params]);
  const defSel = useMemo(() => new Set(params.filter((p) => !p.scale).map((p) => p.name)), [params]);
  const [v, set] = useState(DEF);
  const [sel, setSel] = useState(defSel);
  const [filter, setFilter] = useState("");
  useEffect(() => {
    set({ ...DEF, ...(prefill || {}) });
    setSel(prefill?.only?.length ? new Set(prefill.only) : new Set(defSel));
  }, [nonce, defSel]);
  const isDefault = sel.size === defSel.size && [...sel].every((x) => defSel.has(x));
  // one sentence per parameter by Claude (Sonnet, low effort), stored per name on the server
  const notes = c.param_notes || {}, explaining = !!c.param_notes_running;
  const missing = params.filter((p) => !notes[p.name]).length;
  const shown = params.filter((p) => !filter || `${p.name} ${notes[p.name] || ""}`.toLowerCase().includes(filter.toLowerCase()));
  const pick = (mode) => {
    if (mode === "default") return setSel(new Set(defSel));
    const s = new Set(sel);
    for (const p of shown) mode === "all" ? s.add(p.name) : s.delete(p.name);
    setSel(s);
  };
  const toggle = (name, on) => { const s = new Set(sel); on ? s.add(name) : s.delete(name); setSel(s); };
  const submit = async (e) => {
    e.preventDefault();
    try { startAtToEpoch(v.start_at); } catch (err) { return toast.error(err.message); }
    const d = { ...v, only: isDefault ? "" : [...sel].join(","), not_before: startAtToEpoch(v.start_at), replace: editId || undefined };
    if ((await post("/api/queue/spsa", d)).ok) onDone();
  };
  return (
    <Card>
      <CardTitle>{editId ? "Edit tuning run" : "New tuning run"}</CardTitle>
      <p className="-mt-2 mb-4 text-[13px] text-muted-foreground">SPSA; goes to the queue and starts when no SPRT or other tuning run is using the CPU. The engine build is copied when you queue it.</p>
      <form onSubmit={submit}>
        <FormGrid>
          <Field label="name"><TextF v={v} set={set} k="name" required pattern="[A-Za-z0-9_]{1,40}" placeholder="e.g. run7" /></Field>
          <Field label="engine build"><SelF v={v} set={set} k="binary" options={buildOptions(c)} /></Field>
          <Field label="iterations"><NumF v={v} set={set} k="iterations" min={10} /></Field>
          <Field label="ms per move"><NumF v={v} set={set} k="time" min={1} /></Field>
          <Field label="parallel games"><NumF v={v} set={set} k="threads" min={1} /></Field>


          <Field label="book" wide><SelF v={v} set={set} k="book" size="sm" options={(c.books || []).map((b) => ({ value: b, label: b.replace(".book", "") }))} /></Field>
          <Field label="start from" wide><SelF v={v} set={set} k="start_from" size="sm" options={[{ value: "", label: "engine defaults" }, ...(c.spsa_states || []).map((x) => ({ value: x, label: x.replace("_state.json", "") }))]} /></Field>
          <Field label="fixed options" wide><TextF v={v} set={set} k="extra" placeholder="both sides, e.g. POLICY_SCALE_X100=224" /></Field>
          <Field label="engine tablebase" wide><SelF v={v} set={set} k="engine_tb" size="sm" options={[{ value: "on", label: "both engines search with the 8-piece database (standard)" }, { value: "off", label: "off: engines without database search" }]} /></Field>
          <Field label="start at" wide><StartAt v={v} set={set} st={st} kind="spsa" /></Field>
        </FormGrid>
        <div className="mb-2 mt-5 flex flex-wrap items-center justify-between gap-2.5">
          <span className="text-[13px] text-muted-foreground"><span className="lbl">parameters to tune</span> · {sel.size} of {params.length} selected{isDefault ? " (default)" : ""}</span>
          <span className="flex flex-wrap items-center gap-1.5">
            {missing > 0 || explaining
              ? <Button type="button" size="sm" variant="outline" disabled={explaining} title="Claude explains each parameter in one sentence (Sonnet, read-only; stored)"
                  onClick={() => post("/api/claude/params", {})}><Lightbulb className="h-3.5 w-3.5" />{explaining ? "Claude is explaining…" : `explain ${missing === params.length ? "parameters" : `${missing} new`}`}</Button>
              : <Button type="button" size="sm" variant="ghost" title="explain all parameters again (Claude, Sonnet)" onClick={() => post("/api/claude/params", { fresh: true })}><RotateCcw className="h-3.5 w-3.5" /> explain again</Button>}
            <Input className="h-8 w-44 text-[13px]" placeholder="filter, e.g. LMR or pruning" value={filter} onChange={(e) => setFilter(e.target.value)} />
            {["default", "all", "none"].map((m) => <Button key={m} size="sm" variant="outline" onClick={() => pick(m)}>{m}</Button>)}
          </span>
        </div>
        <div className="max-h-[340px] overflow-auto rounded-lg border">
          <table className="w-full border-separate border-spacing-0 text-[13.5px] tnum">
            <thead><tr>{["", "parameter", "default", "range", "step (end)"].map((h, i) => <th key={i} className={`sticky top-0 z-[1] border-b bg-muted px-2.5 py-2 text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground ${i < 2 ? "text-left" : "text-right"}`}>{h}</th>)}</tr></thead>
            <tbody>
              {shown.map((p) => (
                <tr key={p.name} className="hover:bg-primary/[.04]">
                  <td className="w-9 border-b px-2.5 py-1.5"><Checkbox checked={sel.has(p.name)} onCheckedChange={(on) => toggle(p.name, on)} /></td>
                  <td className="border-b px-2.5 py-1.5 text-left">{p.name}{p.scale && <span className="text-muted-foreground"> (net scale)</span>}
                    {notes[p.name] && <div className="max-w-[520px] whitespace-normal text-[12px] leading-snug text-muted-foreground">{notes[p.name]}</div>}</td>
                  <td className="border-b px-2.5 py-1.5 text-right">{p.default}</td>
                  <td className="border-b px-2.5 py-1.5 text-right text-muted-foreground">{p.min} – {p.max}</td>
                  <td className="border-b px-2.5 py-1.5 text-right text-muted-foreground">{p.c_end}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-1.5 text-xs text-muted-foreground">Unticked parameters stay at their default. The net scales are normally tuned on their own (one-parameter run).</p>
        <div className="mt-4 flex justify-end"><Button type="submit">{editId ? "Save changes" : "Add to queue"}</Button></div>
      </form>
    </Card>
  );
}
