// Claude Code runs started from the page: live view of a run, review of a removal
import { useEffect, useRef, useState } from "react";
import { Sparkles, Square, Check, X, Wrench } from "lucide-react";
import { post } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Pill } from "@/components/common";

// polls the events of a run (tid) while it is open
export function useClaudeRun(tid, live = true) {
  const [v, setV] = useState(null);
  useEffect(() => {
    if (!tid) return;
    let stop = false;
    const tick = async () => {
      const r = await fetch(`/api/claude/task?tid=${tid}`).then((x) => x.json()).catch(() => null);
      if (!stop && r) setV(r);
      const done = r?.events?.some((e) => e.kind === "result");
      if (!stop && live && !done) setTimeout(tick, 800);
    };
    tick();
    return () => { stop = true; };
  }, [tid, live]);
  return v;
}

export function RunView({ events = [], running }) {
  const end = useRef(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "nearest" }); }, [events.length]);
  return (
    <div className="max-h-[55vh] space-y-2 overflow-y-auto rounded-lg border bg-muted px-3.5 py-3 text-[13.5px]">
      {events.map((e, i) => e.kind === "tool"
        ? <div key={i} className="flex items-center gap-1.5 font-mono text-[11.5px] text-muted-foreground"><Wrench className="h-3 w-3 shrink-0" />{e.text}</div>
        : e.kind === "result" ? null
        : <div key={i} className="whitespace-pre-wrap leading-relaxed">{e.text}</div>)}
      {running && <div className="text-muted-foreground"><span className="animate-pulse">●</span> Claude is working…</div>}
      {!events.length && !running && <div className="text-muted-foreground">no output</div>}
      <div ref={end} />
    </div>
  );
}

// read-only analysis of a finished job
export function ExplainButton({ job }) {
  const [tid, setTid] = useState(null), [open, setOpen] = useState(false);
  const run = useClaudeRun(open ? tid : null);
  const start = async () => {
    setOpen(true);
    if (tid) return;
    const r = await post("/api/claude/explain", { id: job.id }, { quiet: true });
    if (r?.tid) setTid(r.tid);
  };
  const done = run?.events?.some((e) => e.kind === "result");
  return (
    <>
      <Button size="icon" variant="ghost" className="h-7 w-7" title="Analyze with Claude (read-only)" onClick={start}><Sparkles /></Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title={`Why did ${job.name} end like this?`} className="max-w-3xl">
          <p className="-mt-1 mb-3 text-xs text-muted-foreground">Claude reads the log and the code (read-only, nothing is changed). It can be wrong; check the evidence it names.</p>
          <RunView events={run?.events || []} running={!!tid && !done} />
          <div className="mt-3 flex justify-end gap-2">
            {tid && !done && <Button variant="outline" onClick={() => post("/api/claude/stop", { tid }, { quiet: true })}><Square className="h-4 w-4" /> Stop</Button>}
            <Button variant="outline" onClick={() => setOpen(false)}>Close</Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}

// diff with coloured lines
const Diff = ({ text }) => (
  <pre className="max-h-[40vh] overflow-auto rounded-lg border bg-muted px-3 py-2 font-mono text-[11.5px] leading-snug">
    {(text || "").split("\n").map((l, i) => (
      <div key={i} className={cn(l.startsWith("+") && !l.startsWith("+++") ? "bg-good/10 text-good" : l.startsWith("-") && !l.startsWith("---") ? "bg-bad/10 text-bad" : l.startsWith("@@") ? "text-primary" : l.startsWith("diff ") ? "mt-2 font-bold" : "")}>{l || " "}</div>
    ))}
  </pre>
);

// removal of an H0 switch by Claude: live view while it runs, then the review
export function RemovalDialog({ open, onOpenChange, rj }) {
  const live = rj?.state === "running" || rj?.state === "queued";
  const run = useClaudeRun(open ? rj?.tid : null, live);
  const [rv, setRv] = useState(null);
  useEffect(() => {
    if (!open || live || !rj?.id) return;
    fetch(`/api/claude/review?job=${rj.id}`).then((x) => x.json()).then(setRv).catch(() => setRv(null));
  }, [open, live, rj?.id, rj?.review]);
  const act = async (a) => { const r = await post(`/api/claude/review/${a}`, { job: rj.id }); if (r?.ok) onOpenChange(false); };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title={`Remove ${rv?.names?.join(", ") || "switch"} (${rj?.state === "queued" ? "queued" : live ? "Claude is working" : "review"})`} className="max-w-5xl">
        {live || !rv?.state ? <RunView events={run?.events || []} running={live} /> : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {rv.bench_ok ? <Pill tone="good">bench unchanged ({rv.bench_ref}) in all builds</Pill>
                : <Pill tone="bad">{rv.build_ok ? `bench changed: ${JSON.stringify(rv.benches)} vs ${rv.bench_ref}` : "build failed"}</Pill>}
              <Pill>{(rv.files || []).length} files</Pill>
              {rv.state !== "pending" && <Pill tone="info">{rv.state}{rv.commit ? ` ${rv.commit}` : ""}</Pill>}
            </div>
            {rv.summary && <div className="whitespace-pre-wrap rounded-lg border bg-muted px-3.5 py-2.5 text-[13.5px]">{rv.summary}</div>}
            <Diff text={rv.diff} />
            {rv.build_tail && <pre className="max-h-40 overflow-auto rounded border bg-muted p-2 text-xs">{rv.build_tail}</pre>}
            {rv.state === "pending" && (
              <div className="flex flex-wrap items-center justify-end gap-2">
                <span className="mr-auto text-xs text-muted-foreground">Commit: only these files, message "Remove {rv.names?.join(", ")} (SPRT {rv.sprt}: H0)" with Claude's summary. Discard: files restored, rebuild queued.</span>
                <Button variant="outline" onClick={() => act("discard")}><X className="h-4 w-4" /> Discard</Button>
                <Button onClick={() => act("commit")} disabled={!rv.bench_ok}><Check className="h-4 w-4" /> Commit</Button>
              </div>
            )}
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
