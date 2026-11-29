// Claude Code runs started from the page: live view of a run, review of a removal
import { useEffect, useRef, useState } from "react";
import { Sparkles, Square, Check, X, Wrench, RotateCcw } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useStatus } from "@/lib/api";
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

// Claude's answers are Markdown (headings, numbered lists, code, tables)
export const Md = ({ children }) => <div className="md"><Markdown remarkPlugins={[remarkGfm]}>{children || ""}</Markdown></div>;

export function RunView({ events = [], running }) {
  const end = useRef(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "nearest" }); }, [events.length]);
  return (
    <div className="max-h-[55vh] space-y-2 overflow-y-auto rounded-lg border bg-muted px-3.5 py-3 text-[13.5px]">
      {events.map((e, i) => e.kind === "tool"
        ? <div key={i} className="flex items-center gap-1.5 font-mono text-[11.5px] text-muted-foreground"><Wrench className="h-3 w-3 shrink-0" />{e.text}</div>
        : e.kind === "result" ? null
        : <Md key={i}>{e.text}</Md>)}
      {running && <div className="text-muted-foreground"><span className="animate-pulse">●</span> Claude is working…</div>}
      {!events.length && !running && <div className="text-muted-foreground">no output</div>}
      <div ref={end} />
    </div>
  );
}

// read-only analysis of a finished job: the button opens the app-level dialog (lib/store),
// so live updates of the table do not close it
export function ExplainButton({ job, onOpen }) {
  const st = useStatus();
  const known = st?.control?.explained?.[job.id];          // an analysis of this job exists
  return (
    <Button size="icon" variant="ghost" className={cn("h-7 w-7", known && "text-primary")} title={known ? "show Claude's analysis" : "Analyze with Claude (read-only)"} onClick={() => onOpen(job)}>
      <Sparkles className={known ? "fill-primary/25" : ""} /></Button>
  );
}

export function ExplainDialog({ job, onClose }) {
  const [tid, setTid] = useState(null), [cached, setCached] = useState(false);
  const run = useClaudeRun(job ? tid : null);
  const start = async (fresh = false) => {
    setTid(null);
    const r = await post("/api/claude/explain", { id: job.id, fresh }, { quiet: true });
    if (r?.tid) { setTid(r.tid); setCached(!!r.cached); }
  };
  useEffect(() => { if (job) start(false); else setTid(null); }, [job?.id]);
  const done = run?.events?.some((e) => e.kind === "result");
  const when = run?.events?.length ? new Date(run.events[run.events.length - 1].t * 1000).toLocaleString("en-GB", { weekday: "short", day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" }) : "";
  return (
    <Dialog open={!!job} onOpenChange={(o) => !o && onClose()}>
      <DialogContent title={`Why did ${job?.name} end like this?`} className="max-w-3xl">
        <p className="-mt-1 mb-3 text-xs text-muted-foreground">
          {cached ? `Saved analysis from ${when}. ` : ""}Claude reads the log and the code (read-only, nothing is changed). It can be wrong; check the evidence it names.</p>
        <RunView events={run?.events || []} running={!!tid && !done} />
        <div className="mt-3 flex justify-end gap-2">
          {tid && !done && <Button variant="outline" onClick={() => post("/api/claude/stop", { tid }, { quiet: true })}><Square className="h-4 w-4" /> Stop</Button>}
          {done && <Button variant="outline" title="runs a new analysis (uses your Claude subscription)" onClick={() => start(true)}><RotateCcw className="h-4 w-4" /> Ask again</Button>}
          <Button variant="outline" onClick={onClose}>Close</Button>
        </div>
      </DialogContent>
    </Dialog>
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

// removal of an H0 switch by Claude: live view while it runs, then the review.
// Opened at app level (lib/store) by job id; polls the job state itself.
export function RemovalDialog({ jobId, onClose }) {
  const [rv, setRv] = useState(null);
  useEffect(() => {
    if (!jobId) { setRv(null); return; }
    let stop = false;
    const tick = async () => {
      const r = await fetch(`/api/claude/review?job=${jobId}`).then((x) => x.json()).catch(() => null);
      if (stop) return;
      if (r) setRv(r);
      if (!r?.state || r.job?.state !== "done") setTimeout(tick, 2000);
    };
    tick();
    return () => { stop = true; };
  }, [jobId]);
  const rj = rv?.job;
  const live = !rj || rj.state === "running" || rj.state === "queued" || !rv?.state;
  const run = useClaudeRun(jobId && rj?.tid ? rj.tid : null, live);
  const act = async (a) => { const r = await post(`/api/claude/review/${a}`, { job: jobId }); if (r?.ok) onClose(); };
  const names = rv?.names?.join(", ") || (rj?.name || "").replace(/_sprt.*$/, "");
  return (
    <Dialog open={!!jobId} onOpenChange={(o) => !o && onClose()}>
      <DialogContent title={`Remove ${names} (${rj?.state === "queued" ? "queued" : live ? "Claude is working" : "review"})`} className="max-w-5xl">
        {live ? <RunView events={run?.events || []} running={rj?.state !== "queued"} /> : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {rv.bench_ok ? <Pill tone="good">bench unchanged ({rv.bench_ref}) in all builds</Pill>
                : <Pill tone="bad">{rv.build_ok ? `bench changed: ${JSON.stringify(rv.benches)} vs ${rv.bench_ref}` : "build failed"}</Pill>}
              <Pill>{(rv.files || []).length} files</Pill>
              {rv.state !== "pending" && <Pill tone="info">{rv.state}{rv.commit ? ` ${rv.commit}` : ""}</Pill>}
            </div>
            {rv.summary && <div className="rounded-lg border bg-muted px-3.5 py-2.5 text-[13.5px]"><Md>{rv.summary}</Md></div>}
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
