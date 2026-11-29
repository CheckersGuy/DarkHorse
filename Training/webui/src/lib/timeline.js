// expected start / end of the queue jobs (shared by the Queue tab and the job forms)
const LANE = { train: "gpu", sprt: "match", spsa: "match" };
const laneOf = (k) => LANE[k] || "tools";

// expected start / end of every queue job (epoch seconds; null = unknown, e.g. after an SPRT).
// Each lane is played through in queue order from the end of its running job.
export function timeline(st) {
  const now = Date.now() / 1000, q = st.control.queue || [], jobs = st.jobs || [];
  const trainRate = (() => { const t = jobs.find((x) => x.kind === "train" && x.running);
    return t?.step?.[3] || (t?.epochs?.length ? t.epochs[t.epochs.length - 1][3] : 0) || 85; })();
  const spsaSecPerIt = (ms) => { const r = jobs.find((x) => x.kind === "spsa" && x.running && x.k > 20 && x.elapsed_min);
    return r ? (r.elapsed_min * 60 / r.k) * (ms / (r.time || ms)) : 0.76 * ms; };
  const duration = (j) => {   // minutes
    if (j.kind === "train") {
      const cnt = st.control.data_counts?.[j.train] || 0, pos = j.train_limit ? Math.min(j.train_limit, cnt || j.train_limit) : cnt;
      return pos ? (Math.floor(pos / 8192) * j.epochs) / trainRate / 60 + 0.5 * j.epochs : null;
    }
    if (j.kind === "spsa") return (j.iterations * spsaSecPerIt(j.time)) / 60;
    return { eval: 1.5, suite: 3, build: 3 }[j.kind] ?? null;   // SPRT: open-ended
  };
  const out = {}, free = { match: now, gpu: now, tools: now };
  // running jobs (from the queue or started by hand) block their lane until their expected end
  for (const r of jobs.filter((x) => x.running)) {
    const end = r.eta_min != null && r.kind !== "sprt" ? now + r.eta_min * 60 : null;
    free[laneOf(r.kind)] = end;
    const qj = q.find((x) => x.state === "running" && x.pid === r.pid);
    if (qj) out[qj.id] = { end };
  }
  for (const j of q) {
    if (j.state === "running" && !out[j.id]) { out[j.id] = { end: free[laneOf(j.kind)] = j.kind === "eval" || j.kind === "suite" || j.kind === "build" ? now + 60 : free[laneOf(j.kind)] }; }
    if (j.state !== "queued") continue;
    const ln = laneOf(j.kind), f = free[ln];
    if (st.control.paused || f == null) { out[j.id] = { start: j.not_before || null, end: null, unknown: true }; free[ln] = null; continue; }
    const start = Math.max(f, j.not_before || 0), d = duration(j);
    const end = d == null ? null : start + d * 60;
    out[j.id] = { start, end, planned: j.not_before && j.not_before >= f };
    free[ln] = end;
  }
  return out;
}
// the earliest start for a new job of `kind`: the expected end of the last job of the same lane
// (lanes run in parallel: training on the GPU, SPRT/tuning on the CPU); unknown ends (an SPRT)
// count as their start; nothing in the lane: now
export function queueEnd(st, kind) {
  const now = Date.now() / 1000;
  if (!st) return now;
  const t = timeline(st), ln = laneOf(kind);
  let end = now;
  for (const r of st.jobs || []) if (r.running && laneOf(r.kind) === ln && r.eta_min != null && r.kind !== "sprt") end = Math.max(end, now + r.eta_min * 60);
  for (const j of st.control?.queue || []) {
    if ((j.state !== "queued" && j.state !== "running") || laneOf(j.kind) !== ln) continue;
    const x = t[j.id] || {};
    end = Math.max(end, x.end || x.start || j.not_before || now);
  }
  return end;
}
