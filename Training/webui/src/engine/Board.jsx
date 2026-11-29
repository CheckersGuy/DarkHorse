import { useMemo } from "react";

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

export default function Board({ fen, flip = false, size = 520, selected, targets = [], lastMove, arrows = [], numbers = true, onSquare, editing }) {
  const { board } = useMemo(() => parseFen(fen), [fen]);
  const xy = (n) => { const [r, c] = rc(n); const R = flip ? 7 - r : r, C = flip ? 7 - c : c; return [C * S + S / 2, R * S + S / 2]; };
  const squares = [];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const dark = (r + c) % 2 === 1;
    squares.push(<rect key={`${r}${c}`} x={c * S} y={r * S} width={S} height={S} fill={dark ? "var(--sq-dark)" : "var(--sq-light)"} />);
  }
  const tset = new Set(targets);
  return (
    <svg viewBox={`0 0 ${8 * S} ${8 * S}`} width="100%" style={{ maxWidth: size }} className="block select-none rounded-lg shadow-card [--sq-dark:#6b8f71] [--sq-light:#efe6d2] dark:[--sq-dark:#3f5e4a] dark:[--sq-light:#c9bfa8]">
      <defs>
        <radialGradient id="pb" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#5a5a5f" /><stop offset="100%" stopColor="#141416" /></radialGradient>
        <radialGradient id="pw" cx="40%" cy="35%" r="70%"><stop offset="0%" stopColor="#ffffff" /><stop offset="100%" stopColor="#d9d3c4" /></radialGradient>
        <marker id="ah" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke" /></marker>
      </defs>
      {squares}
      {lastMove && [lastMove.from, lastMove.to].map((q) => { const [x, y] = xy(q); return <rect key={"lm" + q} x={x - S / 2} y={y - S / 2} width={S} height={S} fill="rgb(250 204 21 / .28)" />; })}
      {Array.from({ length: 32 }, (_, i) => i + 1).map((q) => {
        const [x, y] = xy(q);
        return (
          <g key={q} onClick={() => onSquare?.(q)} style={{ cursor: onSquare ? "pointer" : "default" }}>
            <rect x={x - S / 2} y={y - S / 2} width={S} height={S} fill={selected === q ? "rgb(var(--primary) / .45)" : "transparent"} />
            {numbers && <text x={x - S / 2 + 4} y={y - S / 2 + 13} fontSize="11" fill="rgb(255 255 255 / .75)" fontFamily="ui-monospace, monospace">{q}</text>}
          </g>
        );
      })}
      {Object.entries(board).map(([q, p]) => {
        const [x, y] = xy(+q), b = p.col === "B";
        return (
          <g key={"p" + q} pointerEvents="none">
            <circle cx={x} cy={y + 2.5} r={S * 0.38} fill="rgb(0 0 0 / .35)" />
            <circle cx={x} cy={y} r={S * 0.38} fill={b ? "url(#pb)" : "url(#pw)"} stroke={b ? "#000" : "#a89f8c"} strokeWidth="1.5" />
            <circle cx={x} cy={y} r={S * 0.27} fill="none" stroke={b ? "rgb(255 255 255 / .16)" : "rgb(0 0 0 / .13)"} strokeWidth="1.5" />
            {p.king && <path transform={`translate(${x - 13} ${y - 10})`} d="M2 18 L0 4 L7 10 L13 1 L19 10 L26 4 L24 18 Z" fill={b ? "#e8c35a" : "#b8860b"} stroke={b ? "#6b5310" : "#6b5310"} strokeWidth="1" />}
          </g>
        );
      })}
      {targets.map((q) => { const [x, y] = xy(q); return <circle key={"t" + q} cx={x} cy={y} r={S * 0.14} fill="rgb(var(--primary) / .8)" pointerEvents="none" />; })}
      {arrows.map((a, i) => {
        const [x1, y1] = xy(a.from), [x2, y2] = xy(a.to);
        const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, sh = S * 0.22;
        return <line key={"a" + i} x1={x1 + (dx / L) * sh * 0.6} y1={y1 + (dy / L) * sh * 0.6} x2={x2 - (dx / L) * sh} y2={y2 - (dy / L) * sh}
          stroke={a.color || "rgb(var(--primary))"} strokeOpacity={a.opacity ?? 0.85} strokeWidth={a.width || 9} strokeLinecap="round" markerEnd="url(#ah)" pointerEvents="none" />;
      })}
      {editing && <rect x="1" y="1" width={8 * S - 2} height={8 * S - 2} fill="none" stroke="rgb(var(--warn))" strokeWidth="3" strokeDasharray="10 6" pointerEvents="none" />}
      {tset.size === 0 ? null : null}
    </svg>
  );
}
