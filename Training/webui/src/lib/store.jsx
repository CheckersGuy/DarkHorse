import { createContext, useContext, useRef, useState } from "react";
import { Confirm } from "@/components/ui/dialog";
import { RemovalDialog, ExplainDialog } from "@/components/ClaudePanel";

// app-wide UI state: open "create new" forms with their prefill, confirmation dialogs
const Ctx = createContext(null);
export function UIProvider({ children }) {
  const [forms, setForms] = useState({});      // kind -> {open, prefill, editId, nonce}
  const [dlg, setDlg] = useState(null);
  // Claude windows at app level: tables re-render with every live update and would close them
  const [removalJob, setRemovalJob] = useState(null), [explainJob, setExplainJob] = useState(null), [purposeJob, setPurposeJob] = useState(null);
  const [engineReq, setEngineReq] = useState(null);
  // training runs to compare (Past trainings checkboxes; drawn into the Validation metrics chart)
  const [cmpRuns, setCmpRuns] = useState(() => (new URLSearchParams(location.search).get("cmp") || "").split(",").filter(Boolean).slice(0, 5));   // {games: path, filter}: open in the Engine tab
  const resolver = useRef(null);
  const openForm = (kind, prefill = null, editId = null) => {
    setForms((f) => ({ ...f, [kind]: { open: true, prefill, editId, nonce: Date.now() } }));
    if (location.hash.slice(1) !== kind) location.hash = "#" + kind;
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  const closeForm = (kind) => setForms((f) => ({ ...f, [kind]: { ...(f[kind] || {}), open: false, editId: null } }));
  const closeAll = () => setForms((f) => Object.fromEntries(Object.entries(f).map(([k, v]) => [k, { ...v, open: false, editId: null }])));
  const confirm = (opts) => new Promise((res) => { resolver.current = res; setDlg(opts); });
  const done = (v) => { setDlg(null); resolver.current?.(v); };
  return (
    <Ctx.Provider value={{ forms, openForm, closeForm, closeAll, confirm, openRemoval: setRemovalJob, openExplain: setExplainJob, openPurpose: setPurposeJob,
      engineReq, openEngineGames: (games, filter = "lost") => { setEngineReq({ games, filter, t: Date.now() }); location.hash = "#engine"; },
      clearEngineReq: () => setEngineReq(null), cmpRuns, setCmpRuns }}>
      {children}
      <Confirm open={!!dlg} onOpenChange={(o) => !o && done(false)} title={dlg?.title} text={dlg?.text} danger={dlg?.danger}
        confirmLabel={dlg?.confirmLabel} onConfirm={() => done(true)} />
      <RemovalDialog jobId={removalJob} onClose={() => setRemovalJob(null)} />
      <ExplainDialog job={explainJob} onClose={() => setExplainJob(null)} />
      <ExplainDialog job={purposeJob} mode="purpose" onClose={() => setPurposeJob(null)} />
    </Ctx.Provider>
  );
}
export const useUI = () => useContext(Ctx);
