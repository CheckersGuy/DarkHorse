import { useState } from "react";
import { Check, ChevronDown, ChevronRight, Plus, Trash2, RotateCcw } from "lucide-react";
import { post, useCatalog, useRefreshCatalog } from "@/lib/api";
import { useUI } from "@/lib/store";
import { date, shortDate } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Bar } from "@/components/ui/progress";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { DataTable } from "@/components/DataTable";
import { Chips } from "@/components/common";
import SuiteForm from "@/forms/SuiteForm";

// value with its difference to the embedded net below
function Metric({ v, digits, base: r, better, dd = digits }) {
  if (v == null) return <span className="text-muted-foreground" title="evaluated before this metric existed: re-evaluate">–</span>;
  let d = null;
  if (r != null) {
    const x = v - r, good = better === "low" ? x < 0 : x > 0;
    d = <div className={`text-[11.5px] ${Math.abs(x) < 1e-9 ? "text-muted-foreground" : good ? "text-good" : "text-bad"}`}>{Math.abs(x) < 1e-9 ? "±0" : (x > 0 ? "+" : "") + x.toFixed(dd)}</div>;
  }
  return <>{v.toFixed(digits)}{d}</>;
}

const VKEY = { val_loss: "loss", mae_cp: "mae_cp", sign_acc: "sign_acc", value_acc: "value_acc", value_regret: "value_regret" };
const vget = (f, k) => (f?.eval?.[VKEY[k]] ?? f?.[k] ?? null);

export default function NetworkTab({ st }) {
  const ui = useUI();
  const refresh = useRefreshCatalog();
  const { data } = useCatalog("nets", 20000);
  // the chosen filter is remembered in this browser
  const [kind, setKindRaw] = useState(() => { try { return localStorage.getItem("dh-netkind") ?? "policy"; } catch { return "policy"; } });
  const setKind = (k) => { setKindRaw(k); try { localStorage.setItem("dh-netkind", k); } catch {} };
  const [q, setQ] = useState(""), [open, setOpen] = useState(new Set()), [suite, setSuite] = useState(false);
  const N = data?.nets || [];
  const emb = N.find((r) => r.embedded && r.kind === "policy"), ref = (emb?.embedded_file || emb?.files[0])?.eval;
  const vemb = N.find((r) => r.embedded && r.kind === "value"), vref = vemb?.embedded_file || vemb?.files[0];
  const auto = data?.auto_eval || {};
  const evalState = (f) => (f.eval ? null : auto.unavailable ? auto.unavailable : auto.current === f.path ? "evaluating…" : "waiting for evaluation");
  const queued = new Set((st.control.queue || []).filter((j) => j.kind === "eval" && ["queued", "running"].includes(j.state)).map((j) => j.path));
  const act = async (a, f, r) => {
    if (a === "eval") { await post("/api/queue/eval", { path: f.path }); refresh(); }
    if (a === "suite" && (await ui.confirm({ title: "Run the test suite?", text: `with ${f.path.split("/").pop()} (tools lane of the queue)`, confirmLabel: "Queue" })))
      post("/api/queue/suite", { name: r.run.replace(/[^A-Za-z0-9_]/g, "_").slice(0, 40), net: f.path });
    if (a === "sprt") ui.openForm("sprt", { name: r.run.replace(/[^A-Za-z0-9_]/g, "_").slice(0, 36), mode: r.kind === "policy" ? "time" : "nodes", time: 20, nodes: 6000, elo0: 0, elo1: 3,
      opts1: r.kind === "policy" ? `policy_file=${f.path} POLICY_SCALE_X100=224` : `value_file=${f.path}` });
  };
  const trash = async (r) => {
    const name = r.run.replace(/_[\d.]+M$/, "");
    const res = (st.control.can_resume || {})[name];
    const ok = await ui.confirm({ title: `Move ${r.run} to the trash?`, confirmLabel: "Move to trash", danger: !!res,
      text: <div className="space-y-1.5 text-sm">
        <div>{r.empty ? "The run has no nets." : `${r.files.length} net${r.files.length === 1 ? "" : "s"}`}, its checkpoint folder, the TensorBoard logs and the training log
          (if no other run of that name remains) are moved to Training/Trash. The run name is free again afterwards.</div>
        {res && <div className="font-semibold text-bad">This training can still be resumed ({res.mid_batch ? `paused in epoch ${res.epochs_done + 1}` : `${res.epochs_done} of ${res.epochs} epochs`}); after moving it, only a restore brings that back.</div>}
        <div className="text-muted-foreground">Nothing is deleted: "Restore" in the trash section below moves it all back.</div>
      </div> });
    if (ok) { await post("/api/nets/trash", { run: r.run }); refresh(); }
  };
  const Acts = ({ f, r }) => (
    <span className="inline-flex flex-wrap gap-1.5">
      {(r.kind === "policy" || r.kind === "value") && <><Button size="sm" variant="outline" onClick={() => act("suite", f, r)}>test suite</Button><Button size="sm" variant="outline" onClick={() => act("sprt", f, r)}>SPRT…</Button></>}
    </span>
  );
  const rows = N.filter((r) => (!kind || r.kind === kind) && (!q || r.run.toLowerCase().includes(q.toLowerCase()))).map((r) => {
    const last = r.files[r.files.length - 1] || {};
    const best = r.kind === "value" ? r.files.filter((f) => vget(f, "val_loss") != null).sort((a, b) => vget(a, "val_loss") - vget(b, "val_loss"))[0]
      : r.files.filter((f) => f.eval).sort((a, b) => a.eval.regret - b.eval.regret)[0];
    // the embedded run shows its embedded epoch (the reference for all other rows)
    return { ...r, last, best, show: r.embedded_file || best || last };
  });
  const isValue = kind === "value";
  const m = (key) => (r) => (isValue ? vget(r.show, key) : r.show.eval?.[key]) ?? null;
  const cols = [
    { accessorKey: "run", header: "run", meta: { wrap: true, className: "min-w-[280px]" }, cell: (c) => { const r = c.row.original, isOpen = open.has(r.run);
      const info = r.empty ? "no nets (stopped before the first epoch)" : [r.embedded && r.embedded_file?.epoch >= 0 && `embedded as ${r.embedded_name}: epoch ${r.embedded_file.epoch}`,
        (r.kind === "policy" || r.kind === "value") ? (r.best ? `best: epoch ${r.best.epoch}` : `latest: epoch ${r.last.epoch}`) : r.kind,
        r.files.length > 1 && `${r.files.length} epochs`, date(r.mtime)].filter(Boolean).join(" · ");
      return (<div>
        <button className="inline-flex items-center gap-1 font-semibold" onClick={() => { const s = new Set(open); isOpen ? s.delete(r.run) : s.add(r.run); setOpen(s); }}>
          {isOpen ? <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" /> : <ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />}{r.run}</button>
        <div className="ml-[18px] text-xs text-muted-foreground">{info}</div>
        <div className="ml-[18px] mt-2 flex flex-wrap gap-1.5">
          {!r.empty && <Acts f={r.show} r={r} />}
          {!r.embedded && <Button size="sm" variant="ghost" className="text-muted-foreground hover:text-bad" onClick={() => trash(r)} title="move this run to the trash (restorable)">
            <Trash2 className="h-3.5 w-3.5" /> trash</Button>}
        </div>
      </div>); } },
    ...(isValue ? [
      { id: "val_loss", header: "val loss", accessorFn: m("val_loss"), sortUndefined: "last", cell: (c) => vget(c.row.original.show, "val_loss") == null ? <span className="text-muted-foreground">{evalState(c.row.original.show)}</span> : <Metric v={vget(c.row.original.show, "val_loss")} digits={5} base={c.row.original.show !== vref ? vget(vref, "val_loss") : null} better="low" /> },
      { id: "mae", header: "MAE (cp)", accessorFn: m("mae_cp"), sortDescFirst: false, meta: { tip: "mean absolute error of the prediction, in centipawn-like units" },
        cell: (c) => <Metric v={vget(c.row.original.show, "mae_cp")} digits={1} base={c.row.original.show !== vref ? vget(vref, "mae_cp") : null} better="low" /> },
      { id: "sign", header: "sign acc.", accessorFn: m("sign_acc"), meta: { tip: "share of positions where the predicted side (winning / losing) is right" },
        cell: (c) => <Metric v={vget(c.row.original.show, "sign_acc")} digits={4} base={c.row.original.show !== vref ? vget(vref, "sign_acc") : null} better="high" /> },
      { id: "vacc", header: "value acc.", accessorFn: m("value_acc"), meta: { tip: "choosing the child with the best predicted value picks a move at most 10 worse than the best (tie 10)" },
        cell: (c) => <Metric v={vget(c.row.original.show, "value_acc")} digits={4} base={c.row.original.show !== vref ? vget(vref, "value_acc") : null} better="high" /> },
      { id: "vreg", header: "value regret", accessorFn: m("value_regret"), sortDescFirst: false, meta: { tip: "average loss of the move chosen by the predicted values against the best move" },
        cell: (c) => <Metric v={vget(c.row.original.show, "value_regret")} digits={2} base={c.row.original.show !== vref ? vget(vref, "value_regret") : null} better="low" /> },
    ] : [
      { id: "regret", header: "regret", accessorFn: m("regret"), sortDescFirst: false, cell: (c) => { const e = c.row.original.show.eval; return !e ? <span className="text-muted-foreground">{evalState(c.row.original.show)}</span> : <Metric v={e.regret} digits={2} base={e !== ref ? ref?.regret : null} better="low" />; } },
      { id: "t10", header: "top-1 tie 10", accessorFn: m("top1_tie10"), cell: (c) => { const e = c.row.original.show.eval; return e ? <Metric v={e.top1_tie10} digits={4} base={e !== ref ? ref?.top1_tie10 : null} better="high" /> : null; } },
      { id: "t5", header: "top-1 tie 5", accessorFn: m("top1_tie5"), cell: (c) => { const e = c.row.original.show.eval; return e ? <Metric v={e.top1_tie5} digits={4} base={e !== ref ? ref?.top1_tie5 : null} better="high" /> : null; } },
      { id: "bl", header: "blunder", accessorFn: m("blunder50"), cell: (c) => { const e = c.row.original.show.eval; return e ? <Metric v={e.blunder50} digits={4} /> : null; } },
      { id: "ce", header: "CE", accessorFn: m("ce_hard"), cell: (c) => { const e = c.row.original.show.eval; return e ? <Metric v={e.ce_hard} digits={4} /> : null; } },
    ]),
  ];
  const sub = (r) => open.has(r.run) ? r.files.slice().reverse().map((f) => (
    <tr key={r.run + f.path} className="bg-muted/40">
      <td className="border-b py-1.5 pl-8 pr-2.5 text-left text-[12.5px]"><span className="text-muted-foreground">{f.epoch >= 0 ? `epoch ${f.epoch}` : f.path.split("/").pop()}</span>{f.eval_src && <span className="ml-2 text-[11px] text-muted-foreground" title="no automatic evaluation on this machine: the values come from the training's own validation (only comparable between runs with the same validation file)">({f.eval_src})</span>}{f.embedded && <span className="ml-2 rounded-full bg-primary/15 px-2 py-0.5 text-[11px] font-semibold text-primary">embedded</span>} <span className="ml-2.5 inline-flex"><Acts f={f} r={r} /></span></td>
      {isValue ? [["val_loss", 5, "low"], ["mae_cp", 1, "low"], ["sign_acc", 4, "high"], ["value_acc", 4, "high"], ["value_regret", 2, "low"]].map(([k, d, b]) =>
          <td key={k} className="border-b px-2.5 py-1.5 text-right text-[12.5px]">{vget(f, k) != null ? <Metric v={vget(f, k)} digits={d} base={vget(vref, k)} better={b} /> : k === "val_loss" ? <span className="text-muted-foreground">{evalState(f)}</span> : ""}</td>)
        : f.eval ? ["regret", "top1_tie10", "top1_tie5", "blunder50", "ce_hard"].map((k, i) => <td key={k} className="border-b px-2.5 py-1.5 text-right text-[12.5px]"><Metric v={f.eval[k]} digits={i ? 4 : 2} base={i < 3 ? ref?.[k] : null} better={i ? "high" : "low"} /></td>)
        : <td colSpan={5} className="border-b px-2.5 py-1.5 text-right text-[12.5px] text-muted-foreground">{evalState(f)}</td>}
    </tr>)) : null;
  const S = data?.suites || [];
  return (
    <div className="flex flex-col gap-[18px]">
      <Card>
        <CardTitle right={<span className="flex flex-wrap gap-2">
          <Input className="h-9 w-52" placeholder="search run" value={q} onChange={(e) => setQ(e.target.value)} />
          <span className="inline-flex gap-0.5 rounded-[10px] border bg-muted p-[3px]">
            {[["policy", "policy"], ["value", "value"], ["other", "other"], ["", "all"]].map(([k, l]) => (
              <button key={l} onClick={() => setKind(k)} className={`rounded-[7px] px-3 py-1 text-[13px] font-semibold ${kind === k ? "bg-card text-foreground shadow-card" : "text-muted-foreground hover:text-foreground"}`}>
                {l} <span className="font-normal text-muted-foreground">{N.filter((r) => !k || r.kind === k).length}</span>
              </button>
            ))}
          </span>
          <Button onClick={() => setSuite(true)}><Plus /> Run the test suite</Button>
        </span>}>Networks <span className="font-normal text-muted-foreground">({rows.length} runs)</span></CardTitle>
        {(() => {   // progress of the automatic evaluation of all loadable nets
          const files = N.filter((r) => r.kind === "policy" || r.kind === "value").flatMap((r) => r.files);
          const total = files.length, done = files.filter((f) => f.eval).length;
          return (
            <div className="-mt-1 mb-4 flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px]">
              <span className="lbl text-muted-foreground">automatic evaluation</span>
              <Bar value={total ? (100 * done) / total : 0} thin className="w-48" />
              {done === total && total > 0
                ? <span className="tnum inline-flex items-center gap-1 font-semibold text-good"><Check className="h-4 w-4" strokeWidth={3} />{done} / {total} · all evaluated</span>
                : <span className="tnum"><b className={done / (total || 1) >= 0.5 ? "text-primary" : "text-warn"}>{done} / {total}</b>
                    <span className="text-muted-foreground">{auto.current ? ` · now ${auto.current.split("/").pop()}` : ""}</span></span>}
            </div>
          );
        })()}
        {!data ? <div className="text-sm text-muted-foreground">loading…</div>
          : <DataTable data={rows} columns={cols} renderSub={sub} rowClassName={(r) => (r.embedded ? "bg-primary/[.07]" : "")} getRowId={(r) => r.run} />}
      </Card>
      {(data?.trash || []).length > 0 && (
        <Card>
          <CardTitle>Trash <span className="font-normal text-muted-foreground">({data.trash.length} run{data.trash.length === 1 ? "" : "s"}, in Training/Trash)</span></CardTitle>
          <div className="space-y-1.5">
            {data.trash.map((t) => (
              <div key={t.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[13.5px]">
                <span><b>{t.run}</b> <span className="text-muted-foreground">· {t.nets} net{t.nets === 1 ? "" : "s"}, {t.files.length} items · moved {date(t.when)}</span></span>
                <Button size="sm" variant="outline" onClick={async () => { await post("/api/nets/restore", { id: t.id }); refresh(); }}><RotateCcw className="h-3.5 w-3.5" /> Restore</Button>
              </div>
            ))}
          </div>
        </Card>
      )}
      <Card>
        <CardTitle>Test suite results</CardTitle>
        {!S.length ? <div className="text-sm text-muted-foreground">no results yet</div> : (
          <div className="overflow-x-auto rounded-lg border"><table className="w-full border-separate border-spacing-0 text-[13.5px] tnum">
            <thead><tr>{["run", "options", "build", ...(S[0].summary || []).map((x) => `${x.budget / 1000}k nodes`), "when"].map((h, i) => <th key={i} className={`border-b bg-muted px-2.5 py-2 text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground ${i < 2 ? "text-left" : "text-right"}`}>{h}</th>)}</tr></thead>
            <tbody>{S.map((x, i) => (
              <tr key={i} className="hover:bg-primary/[.04]">
                <td className="border-b px-2.5 py-2 text-left font-semibold">{x.name}</td>
                <td className="max-w-[360px] whitespace-normal border-b px-2.5 py-2 text-left"><Chips items={x.options} /></td>
                <td className="border-b px-2.5 py-2 text-right text-xs text-muted-foreground">{x.binary}<div>{x.git?.commit}{x.git?.dirty ? " + changes" : ""}</div></td>
                {(x.summary || []).map((y, k) => <td key={k} className="border-b px-2.5 py-2 text-right"><span className={y.solved === y.total ? "font-semibold text-good" : y.solved / y.total < 0.5 ? "text-bad" : ""}>{y.solved}/{y.total}</span><div className="text-xs text-muted-foreground">loss {y.mean_loss.toFixed(0)}</div></td>)}
                <td className="border-b px-2.5 py-2 text-right text-muted-foreground">{shortDate(x.when)}</td>
              </tr>))}</tbody>
          </table></div>
        )}
      </Card>
      <Dialog open={suite} onOpenChange={setSuite}>
        <DialogContent title="Run the test suite" className="max-w-3xl"><SuiteForm c={st.control} onDone={() => setSuite(false)} /></DialogContent>
      </Dialog>
    </div>
  );
}
