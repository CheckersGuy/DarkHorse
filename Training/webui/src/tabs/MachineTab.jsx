import { useState } from "react";
import { post, useCatalog } from "@/lib/api";
import { useUI } from "@/lib/store";
import { n, date } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { LineChartBox } from "@/components/charts";
import { Grid, KV, Meter, Pill } from "@/components/common";

const GB = (b) => (b >= 1e12 ? `${(b / 1e12).toFixed(2)} TB` : `${(b / 1e9).toFixed(0)} GB`);

function BuildCard({ c }) {
  const ui = useUI();
  const b = c.build || {}, L = b.last;
  const [exp, setExp] = useState(String(c.bench_expected));
  const state = !L ? <Pill>no build from this page yet</Pill> : !L.build_ok ? <Pill tone="bad">build failed</Pill> : L.bench_ok ? <Pill tone="good">bench OK</Pill> : <Pill tone="bad">bench mismatch</Pill>;
  const setBench = async () => { if (await ui.confirm({ title: `Set the expected bench signature to ${exp}?`, text: "Only after an intended search change.", confirmLabel: "Set" })) post("/api/bench_expected", { value: +exp }); };
  return (
    <Card>
      <CardTitle right={state}>Build & bench</CardTitle>
      {L && <KV className="mb-3" rows={[["last build", `${date(L.when)} · ${L.git?.commit}${L.git?.dirty ? " + uncommitted changes" : ""}`],
        ...Object.entries(L.benches || {}).map(([k, v]) => [k, <span className={v === L.expected ? "" : "text-bad"}>{n(v)} {v === L.expected ? "✓" : `≠ ${n(L.expected)}`}</span>])]} />}
      {b.stale && <p className="mb-2 text-sm text-bad">The binaries are newer than the last bench check (rebuilt outside the page).</p>}
      <p className="text-[13px] text-muted-foreground">Builds MainEngine, -vnni and -avx512 and runs the bench of each (tools lane of the queue). Working tree: {c.git?.commit}{c.git?.dirty ? " + uncommitted changes" : ""}.</p>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-2 text-[13px] text-muted-foreground"><span className="lbl">expected</span> <Input className="h-8 w-32" value={exp} onChange={(e) => setExp(e.target.value)} /><Button size="sm" variant="outline" onClick={setBench}>set</Button></span>
        <Button onClick={() => post("/api/queue/build", {})}>Build & bench</Button>
      </div>
    </Card>
  );
}

export default function MachineTab({ st }) {
  const { data: m } = useCatalog("machine", 5000);
  const thr = st.throttle || {};
  if (!m?.updated) return <Card>Collecting the first samples…</Card>;
  const g = m.gpu, H = m.history || [], t0 = H[0]?.[0] || 0;
  const pts = (i) => H.filter((x) => x[i] != null).map((x) => ({ x: Math.round((x[0] - t0) / 60), y: x[i] }));
  const clock = (p) => new Date((t0 + p * 60) * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const maxc = Math.max(100, ...m.groups.map((x) => x.cpu));
  return (
    <div className="flex flex-col gap-[18px]">
      <Grid>
        <Card><CardTitle>CPU</CardTitle><Meter label="Windows total" value={thr.windows} /><Meter label="WSL (all jobs)" value={m.wsl_cpu} /><Meter label="other Windows programs" value={thr.other} />
          <div className="text-[13px] text-muted-foreground">{m.ncpu} logical CPUs in WSL</div></Card>
        <Card><CardTitle>GPU</CardTitle>{g ? <><Meter label="load" value={g.util} /><Meter label={`memory ${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(1)} GB`} value={g.mem_used} max={g.mem_total} />
          <KV rows={[["temperature", `${g.temp ?? "–"} °C`], ["power", `${Math.round(g.power ?? 0)} / ${Math.round(g.power_limit ?? 0)} W`], ["model", g.name]]} className="text-[13px]" /></> : <div className="text-sm text-muted-foreground">nvidia-smi not available</div>}</Card>
        <Card><CardTitle>Memory (WSL)</CardTitle><Meter label={`used ${((m.mem.total - m.mem.available) / 1e9).toFixed(1)} / ${(m.mem.total / 1e9).toFixed(1)} GB`} value={m.mem.total - m.mem.available} max={m.mem.total} />
          <div className="text-[13px] text-muted-foreground">swap used {(m.mem.swap_used / 1e9).toFixed(1)} GB</div></Card>
        <Card><CardTitle>Disks</CardTitle>{(m.disks || []).map((d) => <Meter key={d.path} label={`${d.label}: ${GB(d.free)} free of ${GB(d.total)}`} value={d.used} max={d.total} />)}
          {(m.disks || []).some((d) => d.path === "/mnt/c" && d.free < 200e9) && <div className="text-sm text-bad">less than 200 GB free on C: (the 8B run needs ~150 GB at the end)</div>}</Card>
      </Grid>
      <Card><CardTitle>CPU per job <span className="font-normal text-muted-foreground">(last 5 s, 100 % = one core)</span></CardTitle>
        <div className="flex flex-col gap-2.5">{m.groups.map((x) => (
          <div key={x.name} className="grid grid-cols-[minmax(160px,240px)_70px_1fr_50px] items-center gap-3 text-sm">
            <span className="truncate">{x.name}</span><span className="tnum text-right">{Math.round(x.cpu)} %</span>
            <div className="h-1.5 overflow-hidden rounded-full bg-muted-foreground/15"><div className="grad h-full rounded-full" style={{ width: `${(100 * x.cpu) / maxc}%` }} /></div>
            <span className="tnum text-right text-muted-foreground">{(x.cpu / 100).toFixed(1)}</span>
          </div>))}</div>
      </Card>
      {H.length > 1 ? <div className="grid gap-[18px] lg:grid-cols-2">
        <Card><CardTitle>WSL CPU <span className="font-normal text-muted-foreground">(%)</span></CardTitle><LineChartBox height={190} data={pts(1)} tipLabel={clock} yFmt={(v) => Math.round(v)} /></Card>
        <Card><CardTitle>GPU load <span className="font-normal text-muted-foreground">(%)</span></CardTitle><LineChartBox height={190} data={pts(2)} tipLabel={clock} yFmt={(v) => Math.round(v)} /></Card>
      </div> : <p className="text-sm text-muted-foreground">The CPU and GPU history charts appear after two minutes.</p>}
      <div className="grid gap-[18px] lg:grid-cols-2"><BuildCard c={st.control} /></div>
    </div>
  );
}
