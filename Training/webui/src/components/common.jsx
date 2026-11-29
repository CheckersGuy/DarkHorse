import { cn } from "@/lib/utils";
import { shortOpt, n } from "@/lib/format";
import { Card, CardTitle } from "./ui/card";
import { Tip } from "./ui/tooltip";

export const Dot = ({ live, className }) => (
  <span className={cn("inline-block h-[7px] w-[7px] shrink-0 rounded-full", live ? "bg-good animate-pulse2" : "bg-muted-foreground/40", className)} />
);
export const Pill = ({ tone = "none", children, className, dot }) => (
  <span className={cn("pill", `tone-${tone}`, className)}>{dot && <span className="h-1.5 w-1.5 rounded-full bg-current" />}{children}</span>
);
// result of a finished job: green = ok / accepted, red = failed / rejected, orange = stopped, blue = informational
export function resultTone(j) {
  const r = j.result || "";
  if (r === "running") return "info";
  if (j.state === "cancelled") return j.result ? "warn" : "none";
  if (/^(ok|H1|bench OK)$/.test(r)) return "good";
  if (/^(failed|H0|BUILD FAILED|bench MISMATCH)$/.test(r)) return "bad";
  if (/^failed/.test(r)) return "bad";
  if (/^(stopped|paused)/.test(r) || j.stopped) return "warn";
  if (/^finished \(/.test(r)) return "good";
  if (j.kind === "suite") {
    const m = r.match(/(\d+)\/(\d+)\s*$/);
    return m ? (+m[1] === +m[2] ? "good" : +m[1] / +m[2] >= 0.5 ? "info" : "bad") : "bad";
  }
  return "none";
}
export function ResultPill({ job: j }) {
  if (j.state === "queued" || j.state === "running") return null;
  const r = j.state === "cancelled" ? j.result || "cancelled" : j.result || (j.stopped ? "stopped" : "finished");
  return <Pill tone={resultTone(j)} className={r.length > 24 ? "max-w-[240px] whitespace-normal rounded-lg text-left leading-snug [overflow-wrap:anywhere]" : ""}>{r}</Pill>;
}
export const Chips = ({ items = [], max = 0 }) => {
  if (!items.length) return null;
  const show = max && items.length > max ? items.slice(0, max) : items;
  return (
    <span className="inline-flex flex-wrap gap-1">
      {show.map((o, i) => <Tip key={i} content={o.length > 30 ? o : null}><span className="chip">{shortOpt(o)}</span></Tip>)}
      {show.length < items.length && <Tip content={items.slice(max).join("\n")}><span className="chip cursor-help">+{items.length - max} more</span></Tip>}
    </span>
  );
};
export const LogCard = ({ lines, path, title = "Log (last lines)" }) =>
  lines && lines.length ? (
    <Card><CardTitle>{title}</CardTitle><pre className="log">{lines.join("\n")}</pre>{path && <div className="mt-2 text-xs text-muted-foreground">{path}</div>}</Card>
  ) : null;
export const KV = ({ rows, className }) => (
  <dl className={cn("grid grid-cols-[max-content_1fr] gap-x-5 gap-y-1.5 text-sm", className)}>
    {rows.filter(Boolean).map(([k, v], i) => [<dt key={"k" + i} className="lbl text-muted-foreground">{k}</dt>, <dd key={"v" + i} className="tnum min-w-0 break-words">{v}</dd>])}
  </dl>
);
export const Meter = ({ label, value, max = 100, right }) => (
  <div className="mb-3">
    <div className="flex justify-between text-[13px] text-muted-foreground"><span className="lbl">{label}</span><span className="tnum">{right ?? (value == null ? "–" : `${Math.round((100 * value) / max)} %`)}</span></div>
    <div className="mt-1 h-2 overflow-hidden rounded-full bg-muted-foreground/15"><div className="grad h-full rounded-full" style={{ width: `${value == null ? 0 : Math.min(100, (100 * value) / max)}%` }} /></div>
  </div>
);
// left column (controls) + main column; on narrow screens the controls go on top
export const SideLayout = ({ side, children }) =>
  side ? (
    <div className="grid items-start gap-[18px] lg:grid-cols-[260px_minmax(0,1fr)]">
      <aside className="flex flex-col gap-[18px] lg:sticky lg:top-[118px]">{side}</aside>
      <div className="flex min-w-0 flex-col gap-[18px]">{children}</div>
    </div>
  ) : <div className="flex flex-col gap-[18px]">{children}</div>;
export const SideCard = ({ title, text, children }) => (
  <Card className="p-4">
    {title && <h2 className="mb-1.5 text-[14.5px] font-bold">{title}</h2>}
    {text && <div className="text-[13px] text-muted-foreground">{text}</div>}
    {children && <div className="mt-3 flex flex-col gap-2">{children}</div>}
  </Card>
);
export const Grid = ({ children, className }) => <div className={cn("grid gap-[18px] [grid-template-columns:repeat(auto-fit,minmax(220px,1fr))]", className)}>{children}</div>;
export const Num = ({ v }) => <span className="tnum">{n(v)}</span>;
