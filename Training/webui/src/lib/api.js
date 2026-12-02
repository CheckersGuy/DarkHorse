import { useEffect, useState, useSyncExternalStore } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

// ---------- live status: server-sent events, polling as fallback ----------
let status = null, lastMsg = 0, connected = false;
// positions generated / rescored, pushed every second (event "live"); the last 60 values for the speed
let live = null, liveHist = [];
const liveSubs = new Set();
const subs = new Set();
const emit = () => subs.forEach((f) => f());
function connect() {
  const es = new EventSource("/api/events");
  es.addEventListener("status", (e) => { status = JSON.parse(e.data); lastMsg = Date.now(); connected = true; emit(); });
  es.onopen = () => { connected = true; lastMsg = Date.now(); emit(); };
  es.addEventListener("live", (e) => {
    live = JSON.parse(e.data); lastMsg = Date.now(); connected = true;
    liveHist = [...liveHist.slice(-59), live];
    liveSubs.forEach((f) => f());
  });
  es.addEventListener("ping", () => { lastMsg = Date.now(); connected = true; emit(); });  // heartbeat every 10 s
  es.onerror = () => { connected = false; emit(); };  // EventSource reconnects by itself
}
let started = false;
const poll = () => fetch("/api/status").then((r) => r.json()).then((s) => { status = s; lastMsg = Date.now(); connected = true; emit(); }).catch(() => { connected = false; emit(); });
function start() {
  if (started) return;
  started = true;
  // ?nolive: plain polling instead of the event stream (fallback, screenshots)
  if (/[?&]nolive/.test(location.search)) { poll(); setInterval(poll, 5000); }
  else { connect(); poll(); }
  setInterval(emit, 5000); // re-evaluate "stale" in the banner
}
const subscribe = (f) => { start(); subs.add(f); return () => subs.delete(f); };
export const useStatus = () => useSyncExternalStore(subscribe, () => status);
export const useConnection = () => {
  useSyncExternalStore(subscribe, () => lastMsg + (connected ? 1 : 0));
  return { connected, ageSec: lastMsg ? (Date.now() - lastMsg) / 1000 : Infinity };
};

// ---------- catalog parts, loaded only by the tabs that show them ----------
// The last answer is kept in the browser (localStorage): after a reload the tab shows it at once
// and the fresh answer replaces it a moment later (it counts as stale, so it is asked for at once).
const saved = (part) => { try { return JSON.parse(localStorage.getItem(`dh-cat-${part}`)) ?? undefined; } catch { return undefined; } };
const save = (part, d) => { try { localStorage.setItem(`dh-cat-${part}`, JSON.stringify(d)); } catch { /* full or blocked */ } return d; };
export const useCatalog = (part, ms = 30000) =>
  useQuery({ queryKey: ["catalog", part], queryFn: () => fetch(`/api/catalog/${part}`).then((r) => r.json()).then((d) => save(part, d)),
    refetchInterval: ms, initialData: () => saved(part), initialDataUpdatedAt: 0 });

// ---------- actions ----------
export async function post(path, body, { quiet } = {}) {
  try {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-DH": "1" }, body: JSON.stringify(body || {}) });
    const d = await r.json();
    if (d.ok) { if (!quiet) toast.success(d.message && d.message !== "ok" ? d.message : "Done"); }
    else toast.error(d.error || "failed");
    return d;
  } catch (e) {
    toast.error(`Server not reachable: ${e}`);
    return { ok: false };
  }
}
export const useRefreshCatalog = () => {
  const qc = useQueryClient();
  return () => qc.invalidateQueries({ queryKey: ["catalog"] });
};

// ---------- hash routing: #tab or #tab/sub ----------
export function useHash() {
  const [h, setH] = useState(() => location.hash.slice(1));
  useEffect(() => { const f = () => setH(location.hash.slice(1)); addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  return h;
}

// live counts: {generated, rescored, t, rateGen, rateRescore} (positions per minute over the last ~10 s)
const subscribeLive = (f) => { start(); liveSubs.add(f); return () => liveSubs.delete(f); };
let liveView = null, liveViewFor = null;
export function useLive() {
  const v = useSyncExternalStore(subscribeLive, () => live);
  if (!v) return null;
  if (liveViewFor !== v) {
    const old = liveHist.find((x) => v.t - x.t <= 10.5) || liveHist[0];
    const dt = v.t - old.t;
    liveView = { ...v, fresh: () => Date.now() / 1000 - v.t < 5,
      rateGen: dt >= 3 ? ((v.generated - old.generated) / dt) * 60 : null,
      rateRescore: dt >= 3 ? ((v.rescored - old.rescored) / dt) * 60 : null };
    liveViewFor = v;
  }
  return liveView;
}
