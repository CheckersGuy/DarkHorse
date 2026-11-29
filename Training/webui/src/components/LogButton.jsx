import { useEffect, useRef, useState } from "react";
import { FileText, RefreshCw } from "lucide-react";
import { Button } from "./ui/button";
import { Dialog, DialogContent } from "./ui/dialog";
import { date } from "@/lib/format";

// "open" next to a log path: shows the end of the log in a dialog (progress lines collapsed)
export function LogButton({ path }) {
  const [open, setOpen] = useState(false), [data, setData] = useState(null), [err, setErr] = useState(null);
  const pre = useRef(null);
  const load = () => fetch(`/api/logfile?path=${encodeURIComponent(path)}`).then((r) => r.json())
    .then((d) => { if (d.error) setErr(d.error); else { setData(d); setErr(null); } }).catch((e) => setErr(String(e)));
  useEffect(() => { if (open) load(); }, [open]);
  useEffect(() => { if (pre.current) pre.current.scrollTop = pre.current.scrollHeight; }, [data]);
  if (!path) return null;
  return (
    <>
      <Button size="sm" variant="outline" className="ml-2 h-6 px-2 align-middle" onClick={() => setOpen(true)}><FileText className="!size-3.5" /> open</Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title={path.split("/").pop()} className="max-w-5xl">
          <div className="mb-2 flex items-center justify-between gap-3 text-xs text-muted-foreground">
            <span className="truncate">{path}{data ? ` · ${(data.size / 1024).toFixed(0)} KB · changed ${date(data.mtime)}` : ""}</span>
            <Button size="sm" variant="outline" onClick={load}><RefreshCw /> refresh</Button>
          </div>
          {err ? <div className="text-sm text-bad">{err}</div>
            : <pre ref={pre} className="log max-h-[70vh]">{data ? data.lines.join("\n") : "loading…"}</pre>}
          <p className="mt-2 text-xs text-muted-foreground">The last {data?.lines?.length ?? "…"} lines; progress lines are collapsed to their latest state.</p>
        </DialogContent>
      </Dialog>
    </>
  );
}
