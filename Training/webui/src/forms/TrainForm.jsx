import { useEffect, useState } from "react";
import { toast } from "sonner";
import { post } from "@/lib/api";
import { cn } from "@/lib/utils";
import { n, shortDate } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Choice } from "@/components/ui/choice";
import { Input } from "@/components/ui/input";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { FormGrid, Field, TextF, NumF, SelF, startAtToEpoch, StartAt } from "./FormKit";

const DEF = { train_limit: "", net: "policy", name: "", l1: 1024, epochs: 40, lr: "5e-3", schedule: "cosine", warmup: "0.01", label_mode: "soft", temperature: 20, start_at: "", train: "", val: "", resume: false, then: "none", then_bounds: "normal", buckets: "128", extra: "" };
export const fromJob = (j) => ({ ...DEF, ...j, extra: (j.extra || []).join(" "), train_limit: j.train_limit ? String(j.train_limit) : "", start_at: "", buckets: String(j.buckets || 128),
  then: j.then_sprt ? "sprt" : "none", then_bounds: j.then_sprt && j.then_sprt.elo0 < 0 ? "nr" : "normal" });

// bucket schemes (Position::bucket_index / Experimental.bucket_ids), the bucket count identifies them
export const BUCKET_SCHEMES = [
  { value: "128", label: "B · 128 buckets", hint: "central squares (current, embedded nets)" },
  { value: "1", label: "A · 1 bucket", hint: "no buckets" },
  { value: "12", label: "C · 12 buckets", hint: "piece count" },
  { value: "32", label: "D · 32 buckets", hint: "piece bands × kings" },
  { value: "36", label: "E · 36 buckets", hint: "piece count × material" },
  { value: "2561", label: "F · 256 buckets", hint: "central squares × phase (≥13 / ≤12 pieces)" },
  { value: "2562", label: "G · 256 buckets", hint: "central squares × kings on the board" },
  { value: "512", label: "I · 512 buckets", hint: "central squares × 4 piece bands" },
];
const schemeLabel = (n) => BUCKET_SCHEMES.find((x) => +x.value === +n)?.label || `${n} buckets`;
const fmtPos = (p) => (p >= 1e9 ? `${(p / 1e9).toFixed(2)}B` : `${(p / 1e6).toFixed(p >= 1e8 ? 0 : 1)}M`);
const epochsText = (r) => `${r.epochs_done}${r.epochs ? ` / ${r.epochs}` : ""} epochs`;

// a fixed setting of a continued run (taken from its checkpoint / log)
const Fixed = ({ children }) => <div className="pt-2 text-sm font-semibold">{children ?? <span className="font-normal text-muted-foreground">from the chosen run</span>}</div>;

function RunTable({ runs, sel, pick }) {
  const [q, setQ] = useState("");
  const shown = runs.filter((r) => !q || r.name.toLowerCase().includes(q.toLowerCase()));
  return (
    <div>
      <Input className="mb-3 h-9 w-64" placeholder="search run" value={q} onChange={(e) => setQ(e.target.value)} autoFocus />
      <div className="max-h-[60vh] overflow-auto rounded-lg border">
        <table className="w-full border-separate border-spacing-0 text-[13.5px] tnum">
          <thead><tr>{["run", "net", "epochs", "data", "last epoch", ""].map((h, i) => <th key={i} className={`sticky top-0 border-b bg-muted px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground ${i < 2 ? "text-left" : "text-right"}`}>{h}</th>)}</tr></thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.run_full} className={cn("hover:bg-primary/[.04]", sel === r.run_full && "bg-primary/10")}>
                <td className="border-b px-3 py-2 font-semibold">{r.name}</td>
                <td className="border-b px-3 py-2">{r.net}</td>
                <td className="border-b px-3 py-2 text-right">{r.epochs_done}{r.epochs ? ` / ${r.epochs}` : ""}</td>
                <td className="border-b px-3 py-2 text-right text-muted-foreground">{r.positions ? fmtPos(r.positions) : "–"}</td>
                <td className="border-b px-3 py-2 text-right text-muted-foreground">{shortDate(r.mtime)}</td>
                <td className="border-b px-3 py-2 text-right">
                  <Button size="sm" variant={sel === r.run_full ? "default" : "outline"} onClick={() => pick(r)}>{sel === r.run_full ? "selected" : "choose"}</Button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function TrainForm({ c, st, prefill, editId, nonce, onDone }) {
  const files = c.data_files || [];
  const cnt = (f) => (c.data_counts?.[f] ? `${(c.data_counts[f] / 1e6).toFixed(1)}M positions` : "");
  const find = (s) => files.find((f) => f.includes(s)) || files[0] || "";
  // only runs that have not reached their epoch count (older runs without a known total are left out)
  const runs = (c.resumable || []).filter((r) => r.epochs && r.epochs_done < r.epochs);
  const [v, set] = useState(DEF);
  const [mode, setMode] = useState("new");
  const [sel, setSel] = useState(null);
  const [picker, setPicker] = useState(false);
  useEffect(() => {
    set({ ...DEF, train: find("train.children"), val: find("new.val"), ...(prefill || {}) });
    setMode(prefill?.resume ? "continue" : "new");
    setSel(null);
  }, [nonce]);
  // continue: name and settings come from the chosen run
  const pick = (r) => {
    setSel(r.run_full);
    set({ ...v, resume: true, name: r.name, net: r.net, l1: r.l1, buckets: String(r.buckets || 128), epochs: r.epochs || v.epochs, lr: r.lr != null ? String(r.lr) : v.lr,
          schedule: r.schedule || v.schedule, warmup: r.warmup != null ? String(r.warmup) : v.warmup, train: r.train || v.train,
          train_limit: r.train_limit ? String(r.train_limit) : "", label_mode: r.label_mode || v.label_mode, temperature: r.temperature ?? v.temperature });
  };
  const chosen = runs.find((r) => r.run_full === sel);
  const submit = async (e) => {
    e.preventDefault();
    if (mode === "continue" && !chosen) return toast.error("Choose the run to continue.");
    try { startAtToEpoch(v.start_at); } catch (err) { return toast.error(err.message); }
    // "250M" / "1.5B" / plain numbers
    const lim = String(v.train_limit || "").trim().replace(/[_,\s]/g, "");
    const m = lim.match(/^(\d+(?:\.\d+)?)([kKmMbB]?)$/);
    if (lim && !m) return toast.error("positions: a number, e.g. 250M or 250000000");
    const train_limit = m ? Math.round(parseFloat(m[1]) * ({ k: 1e3, m: 1e6, b: 1e9 }[m[2].toLowerCase()] || 1)) : 0;
    const then_sprt = v.then === "sprt" ? { elo0: v.then_bounds === "normal" ? 0 : -3, elo1: v.then_bounds === "normal" ? 2 : 1, book: "mixed_40_100.book" } : undefined;
    const d = { ...v, buckets: +v.buckets, resume: mode === "continue", train_limit, not_before: startAtToEpoch(v.start_at), replace: editId || undefined, then_sprt };
    if ((await post("/api/queue/train", d)).ok) onDone();
  };
  const cont = mode === "continue";
  return (
    <Card>
      <CardTitle>{editId ? "Edit training run" : "New training run"}</CardTitle>
      <p className="-mt-2 mb-4 text-[13px] text-muted-foreground">Trainings have their own queue lane: one at a time on the GPU, independent of SPRT and tuning. Output: Networks/&lt;run&gt;_&lt;size&gt;M_&lt;epoch&gt;.quant.</p>
      <form onSubmit={submit}>
        <FormGrid>
          <Field label="start" wide>
            <Choice value={mode} onChange={(x) => { setMode(x); setSel(null); if (x === "new") set({ ...v, resume: false, name: "" }); }}
              options={[{ value: "new", label: "new run" }, { value: "continue", label: "continue from checkpoint", hint: "same run name, from the last saved epoch" }]} />
          </Field>
          {cont && (
            <Field label="run" wide>
              <div className="flex flex-wrap items-center gap-3">
                {chosen ? <span className="rounded-lg border border-primary bg-primary/10 px-3 py-1.5 text-[13.5px] font-semibold shadow-[inset_0_0_0_1px_rgb(var(--primary))]">
                    {chosen.name} <span className="font-normal text-muted-foreground">· {chosen.net} · {epochsText(chosen)}{chosen.positions ? ` · ${fmtPos(chosen.positions)} positions` : ""} · {shortDate(chosen.mtime)}</span></span>
                  : <span className="pt-1 text-sm text-muted-foreground">no checkpoint chosen</span>}
                <Button size="sm" variant="outline" onClick={() => setPicker(true)}>{chosen ? "Change checkpoint" : "Choose checkpoint"}</Button>
              </div>
              <Dialog open={picker} onOpenChange={setPicker}>
                <DialogContent title="Choose the checkpoint to continue" className="max-w-4xl">
                  {runs.length ? <RunTable runs={runs} sel={sel} pick={(r) => { pick(r); setPicker(false); }} />
                    : <p className="text-sm text-muted-foreground">There is no unfinished training run with a checkpoint: every run has reached its number of epochs.</p>}
                </DialogContent>
              </Dialog>
              {chosen && (
                <p className="mt-2 text-[13px]">
                  <b>{chosen.name}</b> continues with epoch {chosen.epochs_done + 1} of {chosen.epochs} ({chosen.epochs - chosen.epochs_done} epochs left),
                  {" "}with the settings it was started with (from its checkpoint and log).
                </p>
              )}
            </Field>
          )}
          <Field label="net">
            {cont ? <Fixed>{chosen?.net}</Fixed>
              : <SelF v={v} set={set} k="net" options={["policy", "value"]} onPick={(x) => set({ ...v, net: x, l1: x === "policy" ? 1024 : 2048 })} />}
          </Field>
          <Field label="run name">
            {cont ? <Fixed>{chosen?.name}</Fixed>
              : <TextF v={v} set={set} k="name" pattern="[A-Za-z0-9_]{1,40}" placeholder={`automatic (e.g. ${v.net}${v.l1}_1130_0145)`} />}
          </Field>
          <Field label="network architecture" wide tip="bucket scheme of the output layers (selected by the position). Other schemes than B need the matching engine build (MainEngine-avx512-vbN / -pbN; the automatic evaluation builds it) and --value_file / --policy_file; the embedded nets use B">
            {cont ? <Fixed>{chosen && `${schemeLabel(chosen.buckets || 128)}`}</Fixed>
              : <Choice value={v.buckets} onChange={(x) => set({ ...v, buckets: x })} options={BUCKET_SCHEMES} />}
          </Field>
          {cont ? <>
            <Field label="L1 (accumulator half)"><Fixed>{chosen?.l1}</Fixed></Field>
            <Field label="epochs"><Fixed>{chosen && `${chosen.epochs} in total`}</Fixed></Field>
            <Field label="peak learning rate"><Fixed>{chosen?.lr}</Fixed></Field>
            <Field label="schedule"><Fixed>{chosen?.schedule}</Fixed></Field>
            <Field label="warm-up (fraction)"><Fixed>{chosen && (chosen.warmup ?? "unknown (0.01 assumed)")}</Fixed></Field>
            <Field label="positions"><Fixed>{chosen && (chosen.positions ? fmtPos(chosen.positions) : "all")}</Fixed></Field>
            {chosen?.net === "policy" && <Field label="labels"><Fixed>{chosen.label_mode}</Fixed></Field>}
            {chosen?.net === "policy" && <Field label="temperature"><Fixed>{chosen.label_mode === "soft" ? chosen.temperature : "–"}</Fixed></Field>}
            <Field label="training data" wide><Fixed>{chosen && (chosen.train || "").split("/").pop()}</Fixed></Field>
          </> : <>
          <Field label="L1 (accumulator half)"><NumF v={v} set={set} k="l1" min={32} /></Field>
          <Field label="epochs"><NumF v={v} set={set} k="epochs" min={1} /></Field>
          <Field label="peak learning rate"><TextF v={v} set={set} k="lr" /></Field>
          <Field label="schedule"><SelF v={v} set={set} k="schedule" options={["cosine", "step"]} /></Field>
          <Field label="warm-up (fraction)"><TextF v={v} set={set} k="warmup" /></Field>
          <Field label="positions" tip="train only on the first N positions of the training file (the files are shuffled, so this is a random subset)">
            <TextF v={v} set={set} k="train_limit" placeholder="all (or e.g. 250M, 1.5B, 500000000)" /></Field>
          {v.net === "policy" && <Field label="labels"><SelF v={v} set={set} k="label_mode" options={["soft", "hard"]} /></Field>}
          {v.net === "policy" && <Field label="temperature"><TextF v={v} set={set} k="temperature" /></Field>}
          <Field label="extra options" wide tip="further train_value.py / train_policy.py options (only these are accepted): --ft8 --residual --res-buckets N --res-depth N --avg --swa-start X --ema-half X --batch-size N --limit-val-batches N --dual-act --optimizer NAME --weight-decay X --min-pieces N --low-keep P">
            <TextF v={v} set={set} k="extra" placeholder="e.g. --ft8 --residual --res-buckets 8 --avg --swa-start 0.8" /></Field>
          <Field label="training data" wide><SelF v={v} set={set} k="train" options={files.map((f) => ({ value: f, label: f.split("/").pop(), hint: [cnt(f), f.startsWith("/mnt/c/") ? "C: drive" : "Linux disk"].filter(Boolean).join(" · "), title: f }))} /></Field>
          </>}
          <Field label="validation data" wide><SelF v={v} set={set} k="val" options={files.map((f) => ({ value: f, label: f.split("/").pop(), hint: [cnt(f), f.startsWith("/mnt/c/") ? "C: drive" : "Linux disk"].filter(Boolean).join(" · "), title: f }))} /></Field>
          <Field label="afterwards" wide tip="after a finished training: once every epoch is evaluated on the validation set, the best epoch (policy: lowest regret, value: lowest loss) is tested against the embedded net">
            <div className="flex flex-wrap items-center gap-3">
              <Choice value={v.then} onChange={(x) => set({ ...v, then: x })} options={[{ value: "none", label: "nothing" }, { value: "sprt", label: "SPRT of the best epoch" }]} />
              {v.then === "sprt" && <Choice size="sm" value={v.then_bounds} onChange={(x) => set({ ...v, then_bounds: x })}
                options={[{ value: "normal", label: "normal [0, 2]" }, { value: "nr", label: "non-regression [-3, 1]" }]} />}
            </div>
            {v.then === "sprt" && <p className="mt-1.5 text-xs text-muted-foreground">
              {(v.net === "value" ? "6,000 nodes per move" : `20 ms per move, POLICY_SCALE_X100 = current default`)} · mixed_40_100 · against the embedded net</p>}
          </Field>
          <Field label="start at" wide><StartAt v={v} set={set} st={st} kind="train" /></Field>
        </FormGrid>
        <div className="mt-5 flex items-center justify-end gap-3">
          <Button type="submit">{editId ? "Save changes" : cont ? "Continue (add to queue)" : "Add to queue"}</Button>
        </div>
      </form>
    </Card>
  );
}
