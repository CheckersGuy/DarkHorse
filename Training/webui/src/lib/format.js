export const n = (x) => Math.round(x || 0).toLocaleString("en-US");
export const big = (x) => (x >= 1e9 ? (x / 1e9).toFixed(2) + "B" : x >= 1e6 ? (x / 1e6).toFixed(1) + "M" : n(x));
export const pct = (a, b) => (b ? Math.min(100, (100 * a) / b) : 0);
const d2 = (v) => String(v).padStart(2, "0");
// one date format everywhere: "Sun 29/11 14:05"
export const date = (t) => {
  if (!t) return "–";
  const d = new Date(t * 1000);
  return `${d.toLocaleDateString("en-GB", { weekday: "short" })} ${d2(d.getDate())}/${d2(d.getMonth() + 1)} ${d2(d.getHours())}:${d2(d.getMinutes())}`;
};
export const shortDate = (t) => {
  if (!t) return "–";
  const d = new Date(t * 1000);
  return `${d2(d.getDate())}/${d2(d.getMonth() + 1)} ${d2(d.getHours())}:${d2(d.getMinutes())}`;
};
export const dur = (m) => (m == null ? "–" : m < 60 ? `${Math.round(m)} min` : `${Math.floor(m / 60)} h ${d2(Math.round(m % 60))} min`);
export const hours = (h) => (h == null ? "–" : h < 1 ? `${Math.round(h * 60)} min` : h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`);
export const signed = (x, digits = 1) => (x > 0 ? "+" : "") + x.toFixed(digits);
export const shortOpt = (o) => o.replace(/=(\/[^ ]*\/)([^/]+)$/, "=…/$2");
export const boundsName = (lo, hi) => ({ "0,3": "normal", "-3,1": "non-regression", "0,2": "stage 2" })[`${+lo},${+hi}`] || "custom";
export const KIND_LABEL = { sprt: "SPRT", spsa: "Tuning", train: "Training", eval: "Evaluation", suite: "Test suite", build: "Build", remove: "Removal", merge: "Merge" };
