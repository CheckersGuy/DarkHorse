import { useEffect, useState } from "react";
import { Palette, X, RotateCcw, Copy } from "lucide-react";
import { toast } from "sonner";
import { cn } from "@/lib/utils";

// experimental style switcher: shown with ?styles (remembered), hidden again with ?styles=off.
// Each dimension is an attribute on <html> (see stylelab.css); the first option = current default.
export const DIMS = [
  ["palette", "Colours", ["indigo", "ocean", "emerald", "plum", "rose", "sand", "graphite", "nord", "solar", "terminal", "contrast"]],
  ["look", "Surfaces", ["soft", "flat", "elevated", "glass", "outline", "inset", "neon", "brutal"]],
  ["font", "Font", ["inter", "geist", "plex", "manrope", "dmsans", "jakarta", "grotesk", "figtree", "segoe", "mono"]],
  ["radius", "Corners", ["default", "sharp", "small", "round", "pill"]],
  ["density", "Density", ["normal", "compact", "roomy"]],
  ["bg", "Background", ["glow", "plain", "grid", "dots", "mesh", "band"]],
  ["labels", "Labels", ["crisp", "plain", "mono", "tiny", "accent"]],
  ["tabs", "Tabs", ["underline", "pills", "segment", "boxed", "solid"]],
  ["header", "Header", ["blur", "solid", "accent", "clear"]],
  ["tiles", "Selected tiles", ["tinted", "filled", "outline", "underline"]],
  ["accent", "Accent", ["gradient", "solid"]],
];
export const PRESETS = {
  "Current": {},
  "Midnight": { palette: "indigo", look: "elevated", font: "geist", radius: "round", bg: "mesh", tabs: "segment", tiles: "filled" },
  "Paper": { palette: "sand", look: "flat", font: "plex", radius: "small", bg: "plain", labels: "plain", tabs: "underline", accent: "solid" },
  "Terminal": { palette: "terminal", look: "outline", font: "mono", radius: "sharp", bg: "grid", labels: "mono", tabs: "boxed", tiles: "outline", accent: "solid" },
  "Glass": { palette: "plum", look: "glass", font: "jakarta", radius: "round", bg: "mesh", tabs: "pills", header: "clear" },
  "Nordic": { palette: "nord", look: "flat", font: "figtree", radius: "small", bg: "plain", tabs: "pills", tiles: "outline", accent: "solid" },
  "Brutal": { palette: "graphite", look: "brutal", font: "grotesk", radius: "sharp", bg: "dots", labels: "tiny", tabs: "solid", tiles: "filled", accent: "solid" },
  "Ocean dense": { palette: "ocean", look: "soft", font: "segoe", density: "compact", bg: "band", labels: "accent", tabs: "underline" },
  "Solar": { palette: "solar", look: "inset", font: "manrope", radius: "default", bg: "plain", tabs: "segment", accent: "solid" },
  "Neon": { palette: "emerald", look: "neon", font: "dmsans", radius: "round", bg: "grid", tabs: "pills", tiles: "outline", header: "solid" },
};
const KEY = "dh-style";
export const loadStyle = () => { try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch { return {}; } };
export function applyStyle(s) {
  const el = document.documentElement;
  for (const [k, , opts] of DIMS) {
    if (s[k] && s[k] !== opts[0]) el.setAttribute("data-" + k, s[k]); else el.removeAttribute("data-" + k);
  }
}

export function useStyleLabFlag() {
  const [on] = useState(() => {
    const m = location.search.match(/[?&]styles(=([^&]*))?/);
    try {
      if (m) (m[2] === "off" ? localStorage.removeItem("dh-stylelab") : localStorage.setItem("dh-stylelab", "1"));
      return localStorage.getItem("dh-stylelab") === "1";
    } catch { return !!m && m[2] !== "off"; }
  });
  return on;
}

export default function StyleLab() {
  const [open, setOpen] = useState(false);
  const [s, setS] = useState(loadStyle);
  useEffect(() => { applyStyle(s); try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {} }, [s]);
  const desc = DIMS.filter(([k, , o]) => s[k] && s[k] !== o[0]).map(([k]) => `${k}=${s[k]}`).join(" ") || "current default";
  if (!open) return (
    <button onClick={() => setOpen(true)} className="fixed bottom-4 right-4 z-50 inline-flex items-center gap-2 rounded-full border bg-card px-4 py-2 text-sm font-semibold shadow-lift hover:border-primary">
      <Palette className="h-4 w-4 text-primary" /> Styles
    </button>
  );
  return (
    <div className="fixed bottom-4 right-4 z-50 flex max-h-[calc(100vh-2rem)] w-[400px] max-w-[calc(100vw-2rem)] flex-col rounded-xl border bg-card shadow-lift">
      <div className="flex items-center gap-2 border-b px-4 py-3">
        <Palette className="h-4 w-4 text-primary" /><b className="text-sm">Style lab</b>
        <span className="flex-1" />
        <button title="copy the current setting" onClick={() => { navigator.clipboard?.writeText(desc); toast.success("Copied: " + desc); }} className="rounded p-1 text-muted-foreground hover:text-foreground"><Copy className="h-4 w-4" /></button>
        <button title="back to the default" onClick={() => setS({})} className="rounded p-1 text-muted-foreground hover:text-foreground"><RotateCcw className="h-4 w-4" /></button>
        <button title="close" onClick={() => setOpen(false)} className="rounded p-1 text-muted-foreground hover:text-foreground"><X className="h-4 w-4" /></button>
      </div>
      <div className="overflow-y-auto px-4 py-3">
        <Group title="Presets">
          {Object.entries(PRESETS).map(([n, p]) => <Opt key={n} on={JSON.stringify(p) === JSON.stringify(s)} onClick={() => setS(p)}>{n}</Opt>)}
        </Group>
        {DIMS.map(([k, title, opts]) => (
          <Group key={k} title={title}>
            {opts.map((o, i) => <Opt key={o} on={(s[k] || opts[0]) === o} onClick={() => setS({ ...s, [k]: i === 0 ? undefined : o })}>{o}</Opt>)}
          </Group>
        ))}
        <p className="mt-1 text-xs text-muted-foreground">Setting: <span className="font-mono">{desc}</span>. Light/dark still via the switch at the top. Hide this panel with <span className="font-mono">?styles=off</span>.</p>
      </div>
    </div>
  );
}

const Group = ({ title, children }) => (
  <div className="mb-3"><div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-muted-foreground">{title}</div><div className="flex flex-wrap gap-1">{children}</div></div>
);
const Opt = ({ on, children, ...p }) => (
  <button {...p} className={cn("rounded-md border px-2 py-0.5 text-[12.5px] capitalize", on ? "border-primary bg-primary/10 font-semibold" : "bg-muted text-muted-foreground hover:text-foreground")}>{children}</button>
);
