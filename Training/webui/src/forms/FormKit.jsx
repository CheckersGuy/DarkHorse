import { cn } from "@/lib/utils";
import { Input, NativeSelect } from "@/components/ui/input";
import { Choice } from "@/components/ui/choice";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { queueEnd } from "@/lib/timeline";

// label | field | label | field (two pairs per row on wide screens), wide fields across the row
export const FormGrid = ({ children }) => (
  <div className="grid items-start gap-x-[18px] gap-y-3 md:grid-cols-[minmax(110px,max-content)_minmax(0,1fr)_minmax(110px,max-content)_minmax(0,1fr)] grid-cols-[minmax(100px,max-content)_minmax(0,1fr)]">{children}</div>
);
export const Field = ({ label, wide, hidden, children, tip }) =>
  hidden ? null : (
    <>
      <label className={cn("lbl pt-2.5 text-[13px] font-medium text-muted-foreground", wide && "col-start-1")} title={tip}>{label}</label>
      <div className={cn("min-w-0", wide && "md:col-span-3")}>{children}</div>
    </>
  );
export const TextF = ({ v, set, k, ...p }) => <Input value={v[k] ?? ""} onChange={(e) => set({ ...v, [k]: e.target.value })} {...p} />;
export const NumF = ({ v, set, k, ...p }) => <Input type="number" value={v[k] ?? ""} onChange={(e) => set({ ...v, [k]: e.target.value })} {...p} />;
export const SelF = ({ v, set, k, options, onPick, ...p }) => (
  <Choice value={v[k] ?? ""} options={options} onChange={(x) => (onPick ? onPick(x) : set({ ...v, [k]: x }))} {...p} />
);
// "start at": only now ... 30 days ahead can be picked (the server accepts up to 30 days)
const localIso = (d) => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
const d2 = (x) => String(x).padStart(2, "0");
const dayKey = (d) => `${d.getFullYear()}-${d2(d.getMonth() + 1)}-${d2(d.getDate())}`;
const fmt = (d) => `${d.toLocaleDateString("en-GB", { weekday: "short" })} ${d2(d.getDate())}/${d2(d.getMonth() + 1)} ${d2(d.getHours())}:${d2(d.getMinutes())}`;

// date / time window: day, hour and minute tiles; everything before `minEpoch` is disabled
function DatePicker({ open, onOpenChange, minEpoch, value, onPick, lane }) {
  const min = new Date(Math.ceil(minEpoch / 300) * 300 * 1000);   // next 5-minute step
  const init = value && new Date(value) >= min ? new Date(value) : min;
  const [day, setDay] = useState(dayKey(init)), [hour, setHour] = useState(init.getHours()), [minute, setMinute] = useState(init.getMinutes() - (init.getMinutes() % 5));
  useEffect(() => { if (open) { setDay(dayKey(init)); setHour(init.getHours()); setMinute(init.getMinutes() - (init.getMinutes() % 5)); } }, [open]);
  const days = Array.from({ length: 14 }, (_, i) => { const d = new Date(min); d.setHours(0, 0, 0, 0); d.setDate(d.getDate() + i); return d; });
  const at = (dk, h, m) => { const [y, mo, dd] = dk.split("-").map(Number); return new Date(y, mo - 1, dd, h, m); };
  const okH = (h) => at(day, h, 55) >= min, okM = (m) => at(day, hour, m) >= min;
  const cand = at(day, hour, minute), valid = cand >= min;
  const tile = (on, dis) => cn("rounded-md border px-2 py-1.5 text-[13px] tnum transition-colors",
    dis ? "cursor-not-allowed border-transparent bg-transparent text-muted-foreground/40 line-through"
      : on ? "border-primary bg-primary/10 font-semibold shadow-[inset_0_0_0_1px_rgb(var(--primary))]" : "bg-muted hover:border-primary/60");
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Choose the start time" className="max-w-2xl">
        <p className="-mt-1 mb-4 text-[13px] text-muted-foreground">Earliest: <b className="text-foreground">{fmt(min)}</b> (after the expected end of the last {lane} in the queue; other job types run in parallel).</p>
        <div className="lbl mb-1.5 text-muted-foreground">day</div>
        <div className="mb-4 grid grid-cols-7 gap-1.5">
          {days.map((d) => (
            <button key={dayKey(d)} type="button" className={tile(dayKey(d) === day, false)} onClick={() => setDay(dayKey(d))}>
              <span className="block text-[11px] text-muted-foreground">{d.toLocaleDateString("en-GB", { weekday: "short" })}</span>{d2(d.getDate())}/{d2(d.getMonth() + 1)}
            </button>
          ))}
        </div>
        <div className="lbl mb-1.5 text-muted-foreground">hour</div>
        <div className="mb-4 grid grid-cols-12 gap-1">
          {Array.from({ length: 24 }, (_, h) => <button key={h} type="button" disabled={!okH(h)} className={tile(h === hour, !okH(h))} onClick={() => setHour(h)}>{d2(h)}</button>)}
        </div>
        <div className="lbl mb-1.5 text-muted-foreground">minute</div>
        <div className="mb-5 grid grid-cols-12 gap-1">
          {Array.from({ length: 12 }, (_, i) => i * 5).map((m) => <button key={m} type="button" disabled={!okM(m)} className={tile(m === minute, !okM(m))} onClick={() => setMinute(m)}>{d2(m)}</button>)}
        </div>
        <div className="flex items-center justify-between gap-3">
          <span className="text-sm">{valid ? <>start <b>{fmt(cand)}</b></> : <span className="text-bad">before the earliest start</span>}</span>
          <Button disabled={!valid} onClick={() => { onPick(localIso(cand)); onOpenChange(false); }}>Use this time</Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

// "start at": "queue next" (end of the queue) or a chosen time (window with day / hour / minute tiles)
export const StartAt = ({ v, set, st, kind }) => {
  const [open, setOpen] = useState(() => /[?&]pickertest/.test(location.search));  // test aid for screenshots
  const dated = !!v.start_at;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Choice value={dated ? "date" : "queue"} onChange={(x) => (x === "queue" ? set({ ...v, start_at: "", start_mode: "queue" }) : setOpen(true))}
        options={[{ value: "queue", label: "queue next" }, { value: "date", label: dated ? fmt(new Date(v.start_at)) : "choose date" }]} />
      {dated && <button type="button" className="text-[13px] font-semibold text-primary hover:underline" onClick={() => setOpen(true)}>change</button>}
      <DatePicker open={open} onOpenChange={setOpen} minEpoch={queueEnd(st, kind)} lane={kind === "train" ? "training run" : "SPRT or tuning run"} value={v.start_at} onPick={(x) => set({ ...v, start_at: x, start_mode: "date" })} />
    </div>
  );
};
// -> epoch seconds for the server; a time in the past (e.g. the form stayed open) is an error
export class PastStart extends Error {}
export const startAtToEpoch = (s) => {
  if (!s) return undefined;
  const t = new Date(s).getTime() / 1000;
  if (t < Date.now() / 1000 - 60) throw new PastStart("start at: this time is in the past");
  return t;
};
export const splitOpts = (s) => (s || "").replace(/,/g, " ").split(/\s+/).filter(Boolean);

// engine builds as short tiles: instruction set, file name as tooltip
const BUILD_LABEL = { "MainEngine-avx512": "AVX-512", "MainEngine-vnni": "VNNI", MainEngine: "AVX2" };
export const buildOptions = (c) => (c.binaries || []).map((b) => ({ value: b.name, label: BUILD_LABEL[b.name] || b.name, title: b.name }));
