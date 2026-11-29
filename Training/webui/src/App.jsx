import EngineTab from "./engine/EngineTab";
import StyleLab, { useStyleLabFlag } from "./StyleLab";
import { Component, useEffect, useRef, useState } from "react";
import { AlertTriangle, Bell } from "lucide-react";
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

class TabBoundary extends Component {
  state = { err: null };
  static getDerivedStateFromError(err) { return { err }; }
  componentDidUpdate(prev) { if (prev.tab !== this.props.tab && this.state.err) this.setState({ err: null }); }
  render() {
    return this.state.err ? (
      <div className="rounded-xl border border-bad/40 bg-bad/10 p-4 text-sm text-bad">This tab failed to render: {String(this.state.err.message || this.state.err)}</div>
    ) : this.props.children;
  }
}

const TABS = [["run", "Data run"], ["sprt", "SPRT"], ["spsa", "Tuning"], ["train", "Training"], ["queue", "Queue"],
              ["nets", "Network"], ["engine", "Engine"], ["machine", "Machine"]];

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
  document.body.dataset.overflow = bad.join(" | ");
}, 1000);

export default function App() {
  const st = useStatus();
  const { connected, ageSec } = useConnection();
  const hash = useHash();
  const ui = useUI();
  const [tab, sub] = (hash || "run").split("/");
  const cur = TABS.some(([k]) => k === tab) ? tab : tab === "control" ? "queue" : tab === "history" ? "sprt" : "run";
  useJobNotifications(st);
  useEffect(() => { if (sub === "new" && ["sprt", "spsa", "train"].includes(cur)) { ui.openForm(cur); history.replaceState(null, "", "#" + cur); } }, [sub, cur]);

  const jobs = st?.jobs || [], q = st?.control?.queue || [];
  const running = jobs.filter((j) => j.running).length + q.filter((j) => j.state === "running" && !["sprt", "spsa", "train"].includes(j.kind)).length;
  const waiting = q.filter((j) => j.state === "queued").length;
  const thr = st?.throttle || {};
  const gen = !st ? "" : st.state === "PAUSED" ? "generation paused" : st.state === "running" ? (thr.active === 0 ? "generation idle" : `generating (${thr.active}/${thr.max})`) : `data run ${st.state}`;
  const live = { run: st?.state === "running" && thr.active > 0, sprt: jobs.some((j) => j.kind === "sprt" && j.running), spsa: jobs.some((j) => j.kind === "spsa" && j.running), train: jobs.some((j) => j.kind === "train" && j.running) };
  const stale = st && (!connected || ageSec > 30);
  const [, bump] = useState(0);
  useEffect(() => { const f = () => bump((x) => x + 1); addEventListener("dh-notify", f); return () => removeEventListener("dh-notify", f); }, []);
  const notifyAsk = "Notification" in window && Notification.permission === "default";
  const styleLab = useStyleLabFlag();

  return (
    <>
      <div className="dh-top sticky top-0 z-30 border-b bg-background/75 backdrop-blur-xl backdrop-saturate-150">
        <div className="mx-auto max-w-[1360px] px-5 pt-3">
          <header className="flex flex-wrap items-center gap-x-3.5 gap-y-2">
            <div className="dh-logo grad-135 grid h-[34px] w-[34px] place-items-center rounded-[10px] text-[13px] font-extrabold text-white shadow-[0_4px_14px_rgb(67_89_232/.35)]">DH</div>
            <h1 className="text-[19px] font-bold tracking-tight">DarkHorse</h1>
            {st && <span className="text-[13px] text-muted-foreground">{running} job{running === 1 ? "" : "s"} running · {waiting} waiting · {gen}</span>}
            <span className="flex-1" />
            {notifyAsk && <button onClick={askNotify} className="inline-flex items-center gap-1.5 text-[12.5px] font-semibold text-muted-foreground hover:text-foreground"><Bell className="h-3.5 w-3.5" /> notify me when jobs end</button>}
            <ThemeSwitch />
          </header>
          <nav className="dh-nav mt-3 flex gap-0.5 overflow-x-auto [scrollbar-width:none]">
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
      <main className="mx-auto max-w-[1360px] px-5 pb-12 pt-[22px]">
        {stale && (
          <div className="mb-[18px] flex items-center gap-2.5 rounded-xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm text-warn">
            <AlertTriangle className="h-4 w-4" /> The control server does not answer{ageSec < Infinity ? ` (last update ${Math.round(ageSec)} s ago)` : ""}. The values shown may be old; it reconnects automatically.
          </div>
        )}
        <TabBoundary tab={cur}>
        {!st ? <div className="text-sm text-muted-foreground">Connecting to the control server…</div>
          : cur === "run" ? <DataRun st={st} />
          : ["sprt", "spsa", "train"].includes(cur) ? <JobTab st={st} kind={cur} />
          : cur === "queue" ? <QueueTab st={st} />
          : cur === "nets" ? <NetworkTab st={st} />
          : cur === "engine" ? <EngineTab />
          : <MachineTab st={st} />}
        </TabBoundary>
        <footer className="mt-7 border-t pt-4 text-xs text-muted-foreground">
          {st && <>Data of {date(st.updated)} (data run) · live updates from the control server · </>}classic page: <a className="text-primary" href="/classic">/classic</a>
        </footer>
      </main>
    </>
  );
}
