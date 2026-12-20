import StyleLab, { useStyleLabFlag } from "./StyleLab";
import { Component, Suspense, lazy, useEffect, useRef, useState } from "react";
// the Engine tab (board, analysis) loads on first use
const EngineTab = lazy(() => import("./engine/EngineTab"));
import { AlertTriangle, Bell, Activity, Swords, BrainCircuit, ListOrdered, Menu, Database, SlidersHorizontal, Network, Cpu, Gauge, X, LineChart } from "lucide-react";
import { useIsPhone } from "@/lib/mobile";
import NowTab from "@/tabs/NowTab";
import { toast } from "sonner";
import { useStatus, useConnection, useHash } from "@/lib/api";
import { useUI } from "@/lib/store";
import { cn } from "@/lib/utils";
import { Dot } from "@/components/common";
import { date } from "@/lib/format";
import DataRun from "@/tabs/DataRun";
import JobTab from "@/tabs/JobTab";
import QueueTab from "@/tabs/QueueTab";
import NetworkTab from "@/tabs/NetworkTab";
import MachineTab from "@/tabs/MachineTab";
import Rehearsal from "@/tabs/Rehearsal";

class TabBoundary extends Component {
  state = { err: null };
  static getDerivedStateFromError(err) { return { err }; }
  componentDidCatch(err) {
    // the page was built anew while open: its tabs' code files got new names. Reload once (not in a loop)
    const msg = String(err?.message || err);
    if (/dynamically imported module|Importing a module script failed|error loading dynamically/i.test(msg)) {
      try {
        if (sessionStorage.getItem("dh-chunk-reload") !== "1") { sessionStorage.setItem("dh-chunk-reload", "1"); window.location.reload(); }
      } catch { window.location.reload(); }
    }
  }
  componentDidUpdate(prev) { if (prev.tab !== this.props.tab && this.state.err) this.setState({ err: null }); }
  render() {
    return this.state.err ? (
      <div className="rounded-xl border border-bad/40 bg-bad/10 p-4 text-sm text-bad">This tab failed to render: {String(this.state.err.message || this.state.err)}</div>
    ) : this.props.children;
  }
}

const TABS = [["now", "Now"], ["run", "Data run"], ["sprt", "SPRT"], ["spsa", "Tuning"], ["train", "Training"], ["queue", "Queue"],
              ["nets", "Network"], ["engine", "Engine"], ["rehearsal", "Rehearsal"], ["machine", "Machine"]];

function ThemeSwitch() {
  const [t, setT] = useState(() => { try { return localStorage.getItem("dh-theme") || "auto"; } catch { return "auto"; } });
  useEffect(() => {
    const mq = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => document.documentElement.classList.toggle("dark", t === "dark" || (t === "auto" && mq.matches));
    apply();
    try { localStorage.setItem("dh-theme", t); } catch {}
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [t]);
  return (
    <div className="inline-flex gap-0.5 rounded-[10px] border bg-muted p-[3px]">
      {["auto", "light", "dark"].map((k) => (
        <button key={k} onClick={() => setT(k)} className={cn("rounded-[7px] px-2.5 py-1 text-[12.5px] font-semibold capitalize text-muted-foreground hover:text-foreground", t === k && "bg-card text-foreground shadow-card")}>{k}</button>
      ))}
    </div>
  );
}

// phones: bottom tab bar (the four most used tabs + "more"), like an app
const BOTTOM = [["now", "Now", Activity], ["sprt", "SPRT", Swords], ["train", "Training", BrainCircuit], ["queue", "Queue", ListOrdered]];
const MORE = [["run", "Data run", Database], ["spsa", "Tuning", SlidersHorizontal], ["nets", "Network", Network], ["engine", "Engine", Cpu], ["rehearsal", "Rehearsal", LineChart], ["machine", "Machine", Gauge]];

function BottomBar({ cur, live, waiting, notifyAsk }) {
  const [more, setMore] = useState(false);
  const ui = useUI();
  const item = (k, label, Icon, extra) => (
    <a key={k} href={"#" + k} onClick={() => { ui.closeAll(); setMore(false); scrollTo(0, 0); }}
      className={cn("relative flex min-h-[56px] flex-1 flex-col items-center justify-center gap-0.5 text-[11px] font-semibold", cur === k ? "text-primary" : "text-muted-foreground")}>
      <span className="relative"><Icon className="h-[22px] w-[22px]" strokeWidth={cur === k ? 2.4 : 1.9} />
        {live?.[k] && <span className="absolute -right-1 -top-0.5 h-2 w-2 rounded-full bg-good ring-2 ring-card" />}
        {extra ? <span className="absolute -right-2.5 -top-1.5 min-w-[17px] rounded-full bg-primary px-1 text-center text-[10px] leading-[17px] text-white">{extra}</span> : null}</span>
      {label}
    </a>
  );
  const inMore = MORE.some(([k]) => k === cur);
  return (
    <>
      {more && (
        <div className="fixed inset-0 z-40 bg-black/30" onClick={() => setMore(false)}>
          <div className="absolute inset-x-0 bottom-0 rounded-t-2xl border-t bg-card p-4 pb-[calc(76px+env(safe-area-inset-bottom))] shadow-lift" onClick={(e) => e.stopPropagation()}>
            <div className="mb-3 flex items-center"><span className="flex-1 text-[15px] font-semibold">More</span>
              <button className="grid h-10 w-10 place-items-center rounded-full text-muted-foreground" onClick={() => setMore(false)} aria-label="close"><X className="h-5 w-5" /></button></div>
            <div className="grid grid-cols-3 gap-2">
              {MORE.map(([k, label, Icon]) => (
                <a key={k} href={"#" + k} onClick={() => { ui.closeAll(); setMore(false); scrollTo(0, 0); }}
                  className={cn("flex min-h-[72px] flex-col items-center justify-center gap-1.5 rounded-xl border text-[12.5px] font-semibold", cur === k ? "border-primary bg-primary/10 text-primary" : "bg-muted text-foreground")}>
                  <span className="relative"><Icon className="h-6 w-6" />{live?.[k] && <span className="absolute -right-1 -top-0.5 h-2 w-2 rounded-full bg-good ring-2 ring-card" />}</span>{label}
                </a>
              ))}
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <span className="text-[13px] text-muted-foreground">theme</span><ThemeSwitch />
              {notifyAsk && <button onClick={askNotify} className="inline-flex min-h-[40px] items-center gap-1.5 text-[13px] font-semibold text-primary"><Bell className="h-4 w-4" /> notify me when jobs end</button>}
            </div>
          </div>
        </div>
      )}
      <nav className="fixed inset-x-0 bottom-0 z-50 flex border-t bg-card/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-xl">
        {BOTTOM.map(([k, label, Icon]) => item(k, label, Icon, k === "queue" && waiting ? waiting : null))}
        <button onClick={() => setMore(!more)} className={cn("relative flex min-h-[56px] flex-1 flex-col items-center justify-center gap-0.5 text-[11px] font-semibold", more || inMore ? "text-primary" : "text-muted-foreground")}>
          <span className="relative"><Menu className="h-[22px] w-[22px]" />{MORE.some(([k]) => live?.[k]) && <span className="absolute -right-1 -top-0.5 h-2 w-2 rounded-full bg-good ring-2 ring-card" />}</span>
          {inMore ? MORE.find(([k]) => k === cur)[1] : "More"}
        </button>
      </nav>
    </>
  );
}

// notification when a job ends (after the user allowed it)
function useJobNotifications(st) {
  const prev = useRef(null);
  useEffect(() => {
    if (!st) return;
    const run = new Map();
    for (const j of st.jobs || []) if (j.running) run.set(j.id, j);
    for (const j of st.control?.queue || []) if (j.state === "running") run.set(j.id, j);
    if (prev.current && "Notification" in window && Notification.permission === "granted") {
      for (const [id, j] of prev.current) if (!run.has(id)) {
        const d = (st.control?.queue || []).find((x) => x.id === id) || (st.jobs || []).find((x) => x.id === id) || j;
        const elo = d.final ? ` · Elo ${d.final.elo.toFixed(1)} ± ${d.final.err.toFixed(1)}` : d.last ? ` · Elo ${d.last.elo.toFixed(1)}` : "";
        new Notification(`DarkHorse: ${d.name} ended`, { body: `${d.result || "finished"}${elo}` });
      }
    }
    prev.current = run;
  }, [st]);
}

// desktop notifications when a job ends: ask the browser and always tell the user what happened
async function askNotify() {
  if (!("Notification" in window)) return toast.error("This browser does not support desktop notifications.");
  const r = await Notification.requestPermission();
  if (r === "granted") {
    toast.success("Notifications are on: you get a desktop notification when a job ends.");
    new Notification("DarkHorse", { body: "Test: notifications work. You will see one like this when a job ends." });
  } else if (r === "denied") {
    toast.error("The browser blocks notifications for this page. Allow them via the icon left of the address bar (site settings → Notifications → Allow) and reload. Windows must allow notifications for the browser too (Settings → System → Notifications).", { duration: 15000 });
  } else {
    toast("The browser did not show the permission request (quiet mode). Click the bell icon in the address bar to allow notifications.", { duration: 12000 });
  }
  window.dispatchEvent(new Event("dh-notify"));
}

// test aid: ?checkoverflow writes every horizontally scrolling element into <body data-overflow>
if (/[?&]checkoverflow/.test(location.search)) setInterval(() => {
  const bad = [...document.querySelectorAll("div,table")].filter((e) => e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).overflowX !== "visible")
    .map((e) => `${e.tagName}.${(e.className || "").toString().slice(0, 40)} ${e.scrollWidth}>${e.clientWidth}`);
  bad.push(`page ${document.documentElement.scrollWidth}>${document.documentElement.clientWidth}`);
  // the deepest elements reaching past the right edge of the window (the cause of a page overflow)
  const vw = document.documentElement.clientWidth;
  const out = [...document.querySelectorAll("body *")].filter((e) => e.getBoundingClientRect().right > vw + 1 && e.getBoundingClientRect().width > 0);
  const leaves = out.filter((e) => !out.some((c) => c !== e && e.contains(c))).slice(0, 12)
    .map((e) => `<${e.tagName.toLowerCase()} ${(e.className?.baseVal ?? e.className ?? "").toString().slice(0, 50)}> ${Math.round(e.getBoundingClientRect().right)}: ${(e.textContent || "").slice(0, 30)}`);
  bad.push("OUT: " + leaves.join(" || "));
  document.body.dataset.overflow = bad.join(" | ");
}, 1000);

export default function App() {
  // a successful load clears the one-time reload flag of TabBoundary (so a later rebuild reloads again)
  useEffect(() => { const t = setTimeout(() => { try { sessionStorage.removeItem("dh-chunk-reload"); } catch { /* storage blocked */ } }, 15000); return () => clearTimeout(t); }, []);
  const st = useStatus();
  const { connected, ageSec } = useConnection();
  const hash = useHash();
  const ui = useUI();
  const phone = useIsPhone();
  // start page: "Now" on phones, the data run on the desktop
  const [tab, sub] = (hash || (phone ? "now" : "run")).split("/");
  const cur = TABS.some(([k]) => k === tab) ? tab : tab === "control" ? "queue" : tab === "history" ? "sprt" : "run";
  useJobNotifications(st);
  useEffect(() => { if (sub === "new" && ["sprt", "spsa", "train"].includes(cur)) { ui.openForm(cur); history.replaceState(null, "", "#" + cur); } }, [sub, cur]);

  const jobs = st?.jobs || [], q = st?.control?.queue || [];
  const running = jobs.filter((j) => j.running).length + q.filter((j) => j.state === "running" && !["sprt", "spsa", "train"].includes(j.kind)).length;
  const waiting = q.filter((j) => j.state === "queued").length;
  const thr = st?.throttle || {};
  const rl = st?.kind === "relabel";
  const gen = !st ? "" : st.state === "PAUSED" ? `${rl ? "relabelling" : "generation"} paused` : st.state === "running" ? (thr.active === 0 ? `${rl ? "relabelling" : "generation"} idle` : `${rl ? "relabelling" : "generating"} (${thr.active}/${thr.max})`) : `data run ${st.state}`;
  const live = { now: false, run: st?.state === "running" && thr.active > 0, sprt: jobs.some((j) => j.kind === "sprt" && j.running), spsa: jobs.some((j) => j.kind === "spsa" && j.running), train: jobs.some((j) => j.kind === "train" && j.running) };
  const stale = st && (!connected || ageSec > 30);
  const [, bump] = useState(0);
  useEffect(() => { const f = () => bump((x) => x + 1); addEventListener("dh-notify", f); return () => removeEventListener("dh-notify", f); }, []);
  const notifyAsk = "Notification" in window && Notification.permission === "default";
  const styleLab = useStyleLabFlag();

  return (
    <>
      <div className="dh-top sticky top-0 z-30 border-b bg-background/75 backdrop-blur-xl backdrop-saturate-150">
        <div className="mx-auto max-w-[1360px] px-5 pt-3 max-md:px-3 max-md:pt-[calc(10px+env(safe-area-inset-top))]">
          <header className="flex flex-wrap items-center gap-x-3.5 gap-y-2 max-md:flex-nowrap max-md:gap-x-2.5 max-md:pb-2.5">
            <div className="dh-logo grad-135 grid h-[34px] w-[34px] place-items-center rounded-[10px] text-[13px] font-extrabold text-white shadow-[0_4px_14px_rgb(67_89_232/.35)]">DH</div>
            <h1 className="text-[19px] font-bold tracking-tight">DarkHorse</h1>
            {st && <span className="text-[13px] text-muted-foreground max-md:min-w-0 max-md:truncate max-md:text-[12px]">{running} job{running === 1 ? "" : "s"} running · {waiting} waiting · {gen}</span>}
            <span className="flex-1 max-md:hidden" />
            {notifyAsk && <button onClick={askNotify} className="inline-flex items-center gap-1.5 text-[12.5px] font-semibold text-muted-foreground hover:text-foreground max-md:hidden"><Bell className="h-3.5 w-3.5" /> notify me when jobs end</button>}
            <span className="max-md:hidden"><ThemeSwitch /></span>
          </header>
          <nav className="dh-nav mt-3 flex gap-0.5 overflow-x-auto [scrollbar-width:none] max-md:hidden">
            {TABS.map(([k, label]) => (
              <a key={k} href={"#" + k} onClick={() => ui.closeAll()}
                className={cn("dh-tab relative inline-flex items-center gap-2 whitespace-nowrap rounded-t-[9px] px-3.5 pb-[11px] pt-[9px] text-sm font-semibold text-muted-foreground transition-colors hover:bg-muted hover:text-foreground", cur === k && "dh-tab-on text-foreground")}>
                {k in live && <Dot live={live[k]} />}
                {label}{k === "queue" && waiting ? ` (${waiting})` : ""}
                {cur === k && <span className="dh-tab-bar grad absolute inset-x-2.5 -bottom-px h-[2.5px] rounded" />}
              </a>
            ))}
          </nav>
        </div>
      </div>
      {styleLab && <StyleLab />}
      {phone && <BottomBar cur={cur} live={live} waiting={waiting} notifyAsk={notifyAsk} />}
      <main className="mx-auto max-w-[1360px] px-5 pb-12 pt-[22px] max-md:px-3 max-md:pt-3">
        {stale && (
          <div className="mb-[18px] flex items-center gap-2.5 rounded-xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm text-warn">
            <AlertTriangle className="h-4 w-4" /> The control server does not answer{ageSec < Infinity ? ` (last update ${Math.round(ageSec)} s ago)` : ""}. The values shown may be old; it reconnects automatically.
          </div>
        )}
        <TabBoundary tab={cur}>
        {!st ? <div className="text-sm text-muted-foreground">Connecting to the control server…</div>
          : cur === "now" ? <NowTab st={st} />
          : cur === "run" ? <DataRun st={st} />
          : ["sprt", "spsa", "train"].includes(cur) ? <JobTab st={st} kind={cur} />
          : cur === "queue" ? <QueueTab st={st} />
          : cur === "nets" ? <NetworkTab st={st} />
          : cur === "rehearsal" ? <Rehearsal />
          : cur === "engine" ? <Suspense fallback={<div className="text-sm text-muted-foreground">loading the Engine tab…</div>}><EngineTab /></Suspense>
          : <MachineTab st={st} />}
        </TabBoundary>
        <footer className="mt-7 border-t pt-4 text-xs text-muted-foreground max-md:hidden">
          {st && <>Data of {date(st.updated)} (data run) · live updates from the control server · </>}classic page: <a className="text-primary" href="/classic">/classic</a>
        </footer>
      </main>
    </>
  );
}
