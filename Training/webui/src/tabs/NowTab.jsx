// "Now": everything that is running on one screen (the phone's start page; also reachable on desktop)
import { useCatalog, useLive } from "@/lib/api";
import { useUI } from "@/lib/store";
import { n, big, date, shortDate, dur, hours, signed, KIND_LABEL } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Bar } from "@/components/ui/progress";
import { Pill, Dot, ResultPill } from "@/components/common";
import { ChevronRight } from "lucide-react";
import { stateLabel } from "@/components/RescoreRuns";

const go = (tab) => { location.hash = tab; window.scrollTo(0, 0); };

// a tappable card: the whole card opens the tab with the details
const Tap = ({ to, title, right, children }) => (
  <Card className="cursor-pointer p-4 transition-colors active:bg-muted" onClick={() => go(to)}>
    <div className="mb-2 flex items-center gap-2">
      <div className="min-w-0 flex-1 truncate text-[15px] font-semibold">{title}</div>
      {right}
      <ChevronRight className="h-4 w-4 shrink-0 text-muted-foreground" />
    </div>
    {children}
  </Card>
);
const Row = ({ label, children }) => (
  <div className="flex items-baseline justify-between gap-3 text-[13.5px]"><span className="text-muted-foreground">{label}</span><span className="text-right font-semibold tnum">{children}</span></div>
);

function Generation({ st }) {
  const live = useLive();
  const gen = live?.generated ?? st.generated, res = live?.rescored ?? st.rescored;
  const relabel = st.kind === "relabel";
  const rescoring = st.phase === "rescoring" || st.rescoring || relabel;
  const done = rescoring ? res : gen, total = st.total || 1;
  const thr = st.throttle || {};
  const state = st.state === "PAUSED" || st.paused ? <Pill tone="warn">paused</Pill>
    : st.state === "running" ? <Pill tone="good" dot>{thr.active === 0 ? "idle" : `${thr.active}/${thr.max} engines`}</Pill> : <Pill>{st.state}</Pill>;
  return (
    <Tap to="run" title={`Data run · ${relabel ? "relabelling" : rescoring ? "rescoring" : "generation"}`} right={state}>
      <div className="text-[22px] font-bold tracking-tight tnum">{big(done)} <span className="text-sm font-semibold text-muted-foreground">/ {big(total)}</span></div>
      <Bar value={(100 * done) / total} className="my-2" thin />
      <Row label="speed (per minute)">{big(rescoring ? st.rate_rescore : st.rate_gen)}</Row>
      {!rescoring && st.gen_done_at && <Row label="generation done">{date(st.gen_done_at)} <span className="font-normal text-muted-foreground">({hours(st.eta_gen_h)})</span></Row>}
      {st.finish_at && <Row label="run finished">{date(st.finish_at)}</Row>}
    </Tap>
  );
}

function Sprt({ j }) {
  const s = j.last;
  if (!s) return <Tap to="sprt" title={j.name} right={<Pill tone="good" dot>running</Pill>}><div className="text-sm text-muted-foreground">no games finished yet</div></Tap>;
  const pos = Math.max(0, Math.min(100, (100 * (s.llr - s.lo)) / (s.hi - s.lo)));
  return (
    <Tap to="sprt" title={<><span className="mr-1.5 text-xs font-semibold uppercase text-muted-foreground">SPRT</span>{j.name}</>} right={<Pill tone="good" dot>running</Pill>}>
      <div className="flex items-baseline gap-2">
        <span className="text-[22px] font-bold tnum">{signed(s.elo)}</span><span className="text-sm text-muted-foreground tnum">± {s.err.toFixed(1)} Elo</span>
        <span className="flex-1" /><span className="text-sm font-semibold tnum">LLR {s.llr.toFixed(2)}</span>
      </div>
      <div className="relative my-2.5 h-2 rounded-full" style={{ background: "linear-gradient(90deg, rgb(var(--bad)/.25), rgb(var(--muted-fg)/.15) 50%, rgb(var(--good)/.25))" }}>
        <div className="absolute -top-[4px] h-4 w-1.5 -translate-x-1/2 rounded bg-primary ring-2 ring-card" style={{ left: `${pos}%` }} />
      </div>
      <Row label="games">{n(s.games)}{j.games_per_hour ? <span className="font-normal text-muted-foreground"> · {n(j.games_per_hour)}/h</span> : null}</Row>
      {j.eta_min != null && <Row label="rough guess">{j.eta_towards} in ~{dur(j.eta_min)}</Row>}
    </Tap>
  );
}

function Train({ j }) {
  const E = j.epochs || [], s = j.step;
  const doneEp = E.length ? E[E.length - 1][0] + 1 : 0;
  const frac = (doneEp + (s ? s[1] / s[2] : 0)) / (j.max_epochs || 1);
  const last = E[E.length - 1], best = E.length ? E.reduce((b, e) => (e[4] < b[4] ? e : b)) : null;
  return (
    <Tap to="train" title={<><span className="mr-1.5 text-xs font-semibold uppercase text-muted-foreground">Training</span>{j.name}</>} right={<Pill tone="good" dot>{j.net}</Pill>}>
      <div className="flex items-baseline gap-2">
        <span className="text-[22px] font-bold tnum">epoch {s ? s[0] : doneEp}</span><span className="text-sm text-muted-foreground">/ {j.max_epochs}</span>
        <span className="flex-1" /><span className="text-sm font-semibold tnum">{(100 * frac).toFixed(1)} %</span>
      </div>
      <Bar value={100 * frac} className="my-2" thin />
      {last && <Row label={`validation loss (epoch ${last[0]})`}>{last[4]?.toFixed(last[4] < 0.1 ? 5 : 3)}{best && best !== last ? <span className="font-normal text-muted-foreground"> · best {best[4].toFixed(best[4] < 0.1 ? 5 : 3)}</span> : null}</Row>}
      {s && <Row label="speed">{s[3]?.toFixed(0)} batches/s</Row>}
      {j.eta_min != null && <Row label="expected end">{date(Date.now() / 1000 + j.eta_min * 60)}</Row>}
    </Tap>
  );
}

function Spsa({ j }) {
  const p = (100 * (j.k || 0)) / (j.iterations || 1);
  return (
    <Tap to="spsa" title={<><span className="mr-1.5 text-xs font-semibold uppercase text-muted-foreground">Tuning</span>{j.name}</>} right={<Pill tone="good" dot>running</Pill>}>
      <div className="flex items-baseline gap-2"><span className="text-[22px] font-bold tnum">{n(j.k)}</span><span className="text-sm text-muted-foreground">/ {n(j.iterations)} iterations</span></div>
      <Bar value={p} className="my-2" thin />
      {j.eta_min != null && <Row label="expected end">{date(Date.now() / 1000 + j.eta_min * 60)}</Row>}
    </Tap>
  );
}

export default function NowTab({ st }) {
  const ui = useUI();
  const { data: hist } = useCatalog("history", 60000);
  const jobs = (st.jobs || []).filter((j) => j.running);
  const q = st.control?.queue || [];
  const tools = q.filter((j) => j.state === "running" && !["sprt", "spsa", "train"].includes(j.kind));
  const waiting = q.filter((j) => j.state === "queued");
  const dayAgo = Date.now() / 1000 - 86400;
  // finished SPRTs (history) and other jobs of the last day, newest first
  const recent = [
    ...(hist?.sprt || []).filter((x) => x.ended).map((x) => ({ t: x.ended, sprt: x })),
    ...q.filter((j) => j.state === "done" && j.ended > dayAgo && j.kind !== "sprt").map((j) => ({ t: j.ended, job: j })),
  ].sort((a, b) => b.t - a.t).slice(0, 8);
  return (
    <div className="mx-auto grid max-w-[720px] grid-cols-[minmax(0,1fr)] gap-3 [&>*]:min-w-0">
      {(st.rescore_runs || []).filter((r) => r.state !== "finished" || r.result).map((r) => (
        <Tap key={r.name} to="run" title={r.title} right={<Pill tone={r.state === "running" ? "good" : r.state === "waiting" ? "warn" : "none"} dot={r.state === "running"}>{stateLabel(r)}</Pill>}>
          <div className="text-[22px] font-bold tracking-tight tnum">{big(r.done)} <span className="text-sm font-semibold text-muted-foreground">/ {big(r.total || 0)}</span></div>
          <Bar value={(100 * r.done) / (r.total || 1)} className="my-2" thin />
          <Row label="speed (per minute)">{r.rate ? big(Math.round(r.rate)) : "–"}</Row>
          {r.finish_at && <Row label="finished">{date(r.finish_at)} <span className="font-normal text-muted-foreground">({hours(r.eta_h)})</span></Row>}
          {r.state === "waiting" && r.waiting_for && <Row label="waiting">{r.waiting_for.replace(/^\S+ \S+ /, "")}</Row>}
        </Tap>
      ))}
      <Generation st={st} />
      {jobs.map((j) => j.kind === "sprt" ? <Sprt key={j.id} j={j} /> : j.kind === "train" ? <Train key={j.id} j={j} /> : <Spsa key={j.id} j={j} />)}
      {tools.map((j) => (
        <Tap key={j.id} to="queue" title={<><span className="mr-1.5 text-xs font-semibold uppercase text-muted-foreground">{KIND_LABEL[j.kind] || j.kind}</span>{j.name}</>} right={<Pill tone="good" dot>running</Pill>}>
          <Row label="started">{date(j.started)}</Row>
        </Tap>
      ))}
      {!jobs.length && !tools.length && <Card className="p-4 text-sm text-muted-foreground">No SPRT, tuning or training running.</Card>}

      <Tap to="queue" title={`Queue · ${waiting.length} waiting`}>
        {!waiting.length ? <div className="text-sm text-muted-foreground">nothing waiting</div> : (
          <div className="grid grid-cols-[minmax(0,1fr)] gap-1">
            {waiting.slice(0, 5).map((j) => (
              <div key={j.id} className="flex items-baseline gap-2 text-[13.5px]">
                <span className="w-[68px] shrink-0 text-[11px] font-semibold uppercase text-muted-foreground">{KIND_LABEL[j.kind] || j.kind}</span>
                <span className="min-w-0 flex-1 truncate font-semibold">{j.name}</span>
                {j.not_before * 1000 > Date.now() && <span className="text-xs text-primary">{shortDate(j.not_before)}</span>}
              </div>
            ))}
            {waiting.length > 5 && <div className="text-xs text-muted-foreground">+ {waiting.length - 5} more</div>}
          </div>
        )}
      </Tap>

      <Card className="p-4">
        <div className="mb-2 text-[15px] font-semibold">Latest results</div>
        <div className="grid grid-cols-[minmax(0,1fr)] gap-2">
          {recent.map(({ sprt: x, job: j }) => x ? (
            <a key={x.log} href="#sprt" className="flex items-center gap-2 text-[13.5px]">
              <span className="min-w-0 flex-1 truncate font-semibold">{x.name.replace(/_sprt_.*$/, "")}</span>
              <Pill tone={x.result === "H1" ? "good" : x.result === "H0" ? "bad" : "warn"}>{x.result || "stopped"}</Pill>
              <span className="w-[92px] text-right tnum">{x.last ? `${signed(x.last.elo)} ± ${x.last.err.toFixed(1)}` : "–"}</span>
              <span className="w-[74px] text-right text-xs text-muted-foreground tnum">{shortDate(x.ended)}</span>
            </a>
          ) : (
            <a key={j.id} href="#queue" className="flex items-center gap-2 text-[13.5px]" title={j.result}
              onClick={(e) => { if (j.kind === "remove" && /^review ready/.test(j.result || "")) { e.preventDefault(); ui.openRemoval(j.id); } }}>
              <span className="min-w-0 flex-1 truncate"><span className="mr-1.5 text-[11px] font-semibold uppercase text-muted-foreground">{KIND_LABEL[j.kind] || j.kind}</span><b>{j.name}</b></span>
              <span className="max-w-[46%] shrink-0 truncate [&>.pill]:max-w-full [&>.pill]:truncate [&>.pill]:whitespace-nowrap"><ResultPill job={j} /></span>
              <span className="w-[74px] shrink-0 text-right text-xs text-muted-foreground tnum">{shortDate(j.ended)}</span>
            </a>
          ))}
          {!recent.length && <div className="text-sm text-muted-foreground">nothing finished yet</div>}
        </div>
      </Card>
      <div className="flex items-center justify-center gap-1.5 text-xs text-muted-foreground"><Dot live /> live · tap a card for the details</div>
    </div>
  );
}
