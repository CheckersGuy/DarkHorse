import { useEffect, useLayoutEffect, useMemo, useRef } from "react";

// English checkers board (squares 1-32, Black on 1-12 at the top, White on 21-32 at the bottom)
export const rc = (n) => { const r = Math.floor((n - 1) / 4); return [r, 2 * ((n - 1) % 4) + (r % 2 === 0 ? 1 : 0)]; };

export function parseFen(fen) {
  const [side, ...parts] = (fen || "").trim().split(":");
  const board = {};
  for (const p of parts) {
    const col = p[0];
    for (const tok of p.slice(1).split(",")) {
      const t = tok.trim();
      if (!t) continue;
      board[+t.replace("K", "")] = { col, king: t.startsWith("K") };
    }
  }
  return { side, board };
}

const S = 64; // square size in SVG units
const MOVE_MS = 120;

// what changed between two boards when it is exactly one move (either direction):
// the piece that moved (from -> to) plus the pieces that vanished (captured) or reappeared
function moveDiff(prev, cur) {
  if (!prev) return null;
  const gone = [], added = [];
  for (const q of new Set([...Object.keys(prev), ...Object.keys(cur)])) {
    const a = prev[q], b = cur[q];
    if (a && (!b || b.col !== a.col)) gone.push(+q);
    if (b && (!a || a.col !== b.col)) added.push(+q);
  }
  // the mover: the one added square, coming from a vanished square of the same colour
  if (added.length < 1 || added.length > 1 + 12 || gone.length < 1) return null;
  const movers = added.filter((q) => gone.some((g) => prev[g].col === cur[q].col));
  if (movers.length !== 1) return null;
  const to = movers[0], from = gone.find((g) => prev[g].col === cur[to].col);
  const fade = gone.filter((g) => g !== from), appear = added.filter((q) => q !== to);
  if (fade.some((g) => prev[g].col === cur[to].col) || appear.some((q) => cur[q].col === cur[to].col)) return null;
  return { from, to, fade, appear, prev };   // prev: the board before, for the fading pieces
}

// ---- board themes (Engine tab selector, remembered per browser) ----
// squares: CSS variables for light / dark squares in light and dark mode; num: square-number colour;
// last: last-move highlight; piece: how men and kings are drawn
export const THEMES = [
  { id: "garden", label: "Garden", cls: "[--sq-dark:#6b8f71] [--sq-light:#efe6d2] dark:[--sq-dark:#3f5e4a] dark:[--sq-light:#c9bfa8]",
    num: "rgb(255 255 255 / .75)", last: "rgb(250 204 21 / .28)" },
  { id: "classic", label: "Tournament", cls: "[--sq-dark:#2f6b3d] [--sq-light:#ecd9a8] dark:[--sq-dark:#244f2f] dark:[--sq-light:#bfae86]",
    num: "rgb(255 255 255 / .8)", last: "rgb(250 204 21 / .3)" },
  { id: "wood", label: "Wood", cls: "[--sq-dark:#6a4325] [--sq-light:#e2c08e] dark:[--sq-dark:#4f321c] dark:[--sq-light:#b89a70]",
    num: "rgb(255 236 200 / .8)", last: "rgb(255 170 60 / .32)", grain: true },
  { id: "flat", label: "Flat", cls: "[--sq-dark:#8ca2ad] [--sq-light:#dee3e6] dark:[--sq-dark:#56656d] dark:[--sq-light:#9aa7ad]",
    num: "rgb(255 255 255 / .85)", last: "rgb(155 199 0 / .42)" },
  { id: "book", label: "Book diagram", cls: "[--sq-dark:#cfcfcf] [--sq-light:#ffffff] dark:[--sq-dark:#9c9c9c] dark:[--sq-light:#dcdcdc]",
    num: "rgb(20 20 20 / .7)", last: "rgb(250 204 21 / .35)", hatch: true },
];
export const themeById = (id) => THEMES.find((t) => t.id === id) || THEMES[0];

const CROWN = "M2 18 L0 4 L7 10 L13 1 L19 10 L26 4 L24 18 Z";
const crownAt = (x, y, scale = 1) => `translate(${x - 13 * scale} ${y - 10 * scale}) scale(${scale})`;

function Piece({ x, y, p, theme = "garden" }) {
  const b = p.col === "B";
  const R = S * 0.38;
  if (theme === "classic") {
    // red ("black" side) and white pieces; a king is two pieces stacked
    const disc = (cy, key) => <g key={key}>
      <circle cx={x} cy={cy + 2.5} r={R} fill="rgb(0 0 0 / .3)" />
      <circle cx={x} cy={cy} r={R} fill={b ? "url(#cr)" : "url(#cw)"} stroke={b ? "#5e0e0e" : "#8f8670"} strokeWidth="1.5" />
      <circle cx={x} cy={cy} r={R * 0.72} fill="none" stroke={b ? "rgb(255 255 255 / .22)" : "rgb(0 0 0 / .12)"} strokeWidth="1.5" />
    </g>;
    return p.king ? <>{disc(y + 6, "lo")}{disc(y - 6, "hi")}</> : disc(y, "one");
  }
  if (theme === "wood") {
    return <>
      <circle cx={x} cy={y + 2.5} r={R} fill="rgb(0 0 0 / .35)" />
      <circle cx={x} cy={y} r={R} fill={b ? "url(#wd)" : "url(#wl)"} stroke={b ? "#1e1208" : "#8a6a3e"} strokeWidth="1.5" />
      {[0.78, 0.55, 0.32].map((k) => <circle key={k} cx={x} cy={y} r={R * k} fill="none" stroke={b ? "rgb(255 220 170 / .14)" : "rgb(90 55 20 / .22)"} strokeWidth="1.2" />)}
      {p.king && <path transform={crownAt(x, y, 0.85)} d={CROWN} fill={b ? "#d9a441" : "#7a4a1c"} stroke={b ? "#3b2410" : "#3b2410"} strokeWidth="1" />}
    </>;
  }
  if (theme === "flat") {
    return <>
      <circle cx={x} cy={y} r={R} fill={b ? "#2b2b2b" : "#f7f7f7"} stroke={b ? "#111" : "#3c3c3c"} strokeWidth="2" />
      {p.king && <path transform={crownAt(x, y, 0.75)} d={CROWN} fill={b ? "#f7f7f7" : "#2b2b2b"} />}
    </>;
  }
  if (theme === "book") {
    return <>
      <circle cx={x} cy={y} r={R} fill={b ? "#111" : "#fff"} stroke="#111" strokeWidth="2.5" />
      {!b && <circle cx={x} cy={y} r={R * 0.7} fill="none" stroke="#111" strokeWidth="1" />}
      {p.king && <path transform={crownAt(x, y, 0.75)} d={CROWN} fill={b ? "#fff" : "#111"} />}
    </>;
  }
  return <>
    <circle cx={x} cy={y + 2.5} r={R} fill="rgb(0 0 0 / .35)" />
    <circle cx={x} cy={y} r={R} fill={b ? "url(#pb)" : "url(#pw)"} stroke={b ? "#000" : "#a89f8c"} strokeWidth="1.5" />
    <circle cx={x} cy={y} r={S * 0.27} fill="none" stroke={b ? "rgb(255 255 255 / .16)" : "rgb(0 0 0 / .13)"} strokeWidth="1.5" />
    {p.king && <path transform={`translate(${x - 13} ${y - 10})`} d={CROWN} fill={b ? "#e8c35a" : "#b8860b"} stroke="#6b5310" strokeWidth="1" />}
  </>;
}

// slides from (dx, dy) relative to its square to its square
function MovingPiece({ x, y, dx, dy, p, theme }) {
  const g = useRef(null);
  useLayoutEffect(() => {
    const el = g.current;
    if (!el) return;
    // start position without transition, a forced layout, then the transition in the same frame
    // (no two-frame wait before the piece starts to move)
    el.style.transition = "none";
    el.style.transform = `translate(${dx}px, ${dy}px)`;
    el.getBoundingClientRect();
    el.style.transition = `transform ${MOVE_MS}ms cubic-bezier(.2,.7,.3,1)`;
    el.style.transform = "translate(0px, 0px)";
  }, [x, y, dx, dy]);
  return <g ref={g} pointerEvents="none"><Piece x={x} y={y} p={p} theme={theme} /></g>;
}

// fades a piece out (captured) or in (a capture taken back)
function FadingPiece({ x, y, p, out, theme }) {
  const g = useRef(null);
  useLayoutEffect(() => {
    const el = g.current;
    if (!el) return;
    el.style.transition = "none";
    el.style.opacity = out ? "1" : "0";
    el.getBoundingClientRect();
    el.style.transition = `opacity ${MOVE_MS}ms ease-out`;
    el.style.opacity = out ? "0" : "1";
  }, [x, y, out]);
  return <g ref={g} pointerEvents="none"><Piece x={x} y={y} p={p} theme={theme} /></g>;
}

export default function Board({ fen, flip = false, size = 520, selected, targets = [], lastMove, arrows = [], numbers = true, onSquare, editing, theme = "garden" }) {
  const T = themeById(theme);
  const { board } = useMemo(() => parseFen(fen), [fen]);
  // animation of a single move (also stepping back); bigger jumps switch without one
  const prev = useRef(null), prevFlip = useRef(flip);
  const anim = useMemo(() => (prevFlip.current === flip ? moveDiff(prev.current, board) : null), [board]);
  useEffect(() => { prev.current = board; prevFlip.current = flip; }, [board, flip]);
  const xy = (n) => { const [r, c] = rc(n); const R = flip ? 7 - r : r, C = flip ? 7 - c : c; return [C * S + S / 2, R * S + S / 2]; };
  const squares = [];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const dark = (r + c) % 2 === 1;
    squares.push(<rect key={`${r}${c}`} x={c * S} y={r * S} width={S} height={S} fill={dark ? "var(--sq-dark)" : "var(--sq-light)"} />);
    if (dark && T.hatch) squares.push(<rect key={`h${r}${c}`} x={c * S} y={r * S} width={S} height={S} fill="url(#hatch)" />);
  }
  const tset = new Set(targets);
  return (
    <svg viewBox={`0 0 ${8 * S} ${8 * S}`} width="100%" style={{ maxWidth: size }} className={`block select-none rounded-lg shadow-card ${T.cls}`}>
      <defs>
        <radialGradient id="pb" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#5a5a5f" /><stop offset="100%" stopColor="#141416" /></radialGradient>
        <radialGradient id="pw" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#ffffff" /><stop offset="100%" stopColor="#d9d3c4" /></radialGradient>
        <radialGradient id="cr" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#e2574c" /><stop offset="100%" stopColor="#9b1717" /></radialGradient>
        <radialGradient id="cw" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#fffdf6" /><stop offset="100%" stopColor="#e3dac3" /></radialGradient>
        <radialGradient id="wd" cx="40%" cy="35%" r="75%"><stop offset="0%" stopColor="#6b4527" /><stop offset="100%" stopColor="#2b1a0c" /></radialGradient>
        <radialGradient id="wl" cx="40%" cy="35%" r="75%"><stop offset="0%" stopColor="#fbeed2" /><stop offset="100%" stopColor="#d9bb8a" /></radialGradient>
        <pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" stroke="rgb(0 0 0 / .28)" strokeWidth="2" /></pattern>
        <pattern id="grain" width="64" height="16" patternUnits="userSpaceOnUse"><path d="M0 4 Q16 1 32 4 T64 4 M0 11 Q16 14 32 11 T64 11" fill="none" stroke="rgb(60 30 5 / .12)" strokeWidth="1.2" /></pattern>
        <marker id="ah" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke" /></marker>
      </defs>
      {squares}
      {T.grain && <rect x="0" y="0" width={8 * S} height={8 * S} fill="url(#grain)" pointerEvents="none" />}
      {lastMove && [lastMove.from, lastMove.to].map((q) => { const [x, y] = xy(q); return <rect key={"lm" + q} x={x - S / 2} y={y - S / 2} width={S} height={S} fill={T.last} />; })}
      {Array.from({ length: 32 }, (_, i) => i + 1).map((q) => {
        const [x, y] = xy(q);
        return (
          <g key={q} onClick={() => onSquare?.(q)} style={{ cursor: onSquare ? "pointer" : "default" }}>
            <rect x={x - S / 2} y={y - S / 2} width={S} height={S} fill={selected === q ? "rgb(var(--primary) / .45)" : "transparent"} />
            {numbers && <text x={x - S / 2 + 4} y={y - S / 2 + 13} fontSize="11" fill={T.num} fontFamily="ui-monospace, monospace">{q}</text>}
          </g>
        );
      })}
      {anim && anim.fade.map((q) => { const [x, y] = xy(q); return anim.prev[q] ? <FadingPiece key={`f${fen}${q}`} x={x} y={y} p={anim.prev[q]} out theme={T.id} /> : null; })}
      {Object.entries(board).map(([q, p]) => {
        const [x, y] = xy(+q);
        if (anim && +q === anim.to) {
          const [fx, fy] = xy(anim.from);
          return <MovingPiece key={`m${fen}`} x={x} y={y} dx={fx - x} dy={fy - y} p={p} theme={T.id} />;
        }
        if (anim && anim.appear.includes(+q)) return <FadingPiece key={`a${fen}${q}`} x={x} y={y} p={p} theme={T.id} />;
        return <g key={"p" + q} pointerEvents="none"><Piece x={x} y={y} p={p} theme={T.id} /></g>;
      })}
      {targets.map((q) => { const [x, y] = xy(q); return <circle key={"t" + q} cx={x} cy={y} r={S * 0.14} fill="rgb(var(--primary) / .8)" pointerEvents="none" />; })}
      {arrows.map((a, i) => {
        const [x1, y1] = xy(a.from), [x2, y2] = xy(a.to);
        const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, sh = S * 0.22;
        return <line key={"a" + i} x1={x1 + (dx / L) * sh * 0.6} y1={y1 + (dy / L) * sh * 0.6} x2={x2 - (dx / L) * sh} y2={y2 - (dy / L) * sh}
          stroke={a.color || "rgb(var(--primary))"} strokeOpacity={a.opacity ?? 0.85} strokeWidth={a.width || 9} strokeLinecap="round" markerEnd="url(#ah)" pointerEvents="none"
          strokeDasharray={a.dash ? "2 16" : undefined} />;
      })}
      {editing && <rect x="1" y="1" width={8 * S - 2} height={8 * S - 2} fill="none" stroke="rgb(var(--warn))" strokeWidth="3" strokeDasharray="10 6" pointerEvents="none" />}
      {tset.size === 0 ? null : null}
    </svg>
  );
}
