// Phone layout helpers (below 768 px: bottom tab bar, "Now" start page, tables as cards)
import { useSyncExternalStore } from "react";

const MQ = "(max-width: 767px)";
const mq = typeof window !== "undefined" ? matchMedia(MQ) : null;
const sub = (f) => { mq?.addEventListener("change", f); return () => mq?.removeEventListener("change", f); };
export const isPhone = () => !!mq?.matches;
export const useIsPhone = () => useSyncExternalStore(sub, isPhone);

// Tables become cards on phones (CSS in index.css, `table.dh-stack` is every table on the page).
// The cards need each cell's column name: copied from the table head into data-label.
// One observer for the whole page: tables of every tab, also ones rendered later.
function label(table) {
  const head = table.tHead?.rows?.[table.tHead.rows.length - 1];
  if (!head) return;
  const names = [];
  for (const th of head.cells) {
    const t = (th.textContent || "").trim();
    for (let k = 0; k < (th.colSpan || 1); k++) names.push(t);
  }
  for (const body of table.tBodies) for (const tr of body.rows) {
    let col = 0;
    for (const td of tr.cells) {
      const want = td.colSpan > 1 ? "" : names[col] || "";
      if (td.dataset.label !== want) td.dataset.label = want;
      col += td.colSpan || 1;
    }
  }
}
let pending = false;
function labelAll() {
  pending = false;
  for (const t of document.querySelectorAll("main table")) label(t);
}
export function startTableLabels() {
  const run = () => { if (!pending) { pending = true; requestAnimationFrame(labelAll); } };
  new MutationObserver(() => { if (isPhone()) run(); }).observe(document.body, { childList: true, subtree: true, characterData: true });
  sub(run);
  run();
}
