import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from "recharts";
import { ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, FlipVertical2, Pencil, Play, Square, ClipboardPaste, RotateCcw } from "lucide-react";
import { cn } from "@/lib/utils";
import { useUI } from "@/lib/store";
import { n, big } from "@/lib/format";
import { Card, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input, NativeSelect } from "@/components/ui/input";
import { Choice } from "@/components/ui/choice";
import { Checkbox } from "@/components/ui/checkbox";
import { Bar } from "@/components/ui/progress";
import { Pill } from "@/components/common";
import Board, { parseFen, THEMES } from "./Board";

// ---------------------------------------------------------------- helpers
async function api(path, body) {
  try {
    const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json", "X-DH": "1" }, body: JSON.stringify(body) });
    const d = await r.json();
    if (d.ok === false || d.error) { toast.error(d.error || "failed"); return null; }
    return d;
  } catch (e) { toast.error(`Server not reachable: ${e}`); return null; }
}
const START = "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12";
const sq = (m) => { const x = String(m).split(/[-x]/).map(Number); return { from: x[0], to: x[x.length - 1] }; };
export const fmtScore = (s) => {
  if (s == null) return "–";
  const a = Math.abs(s);
  if (a >= 12000) return `${s > 0 ? "win" : "loss"} in ${13000 - a}`;
  if (a >= 9000) return `TB ${s > 0 ? "win" : "loss"}`;
  return (s > 0 ? "+" : "") + s;
};
const toFen = (side, board) => {
  const part = (c) => c + Object.keys(board).map(Number).filter((q) => board[q].col === c).sort((a, b) => a - b).map((q) => (board[q].king ? "K" : "") + q).join(",");
  return `${side}:${part("W")}:${part("B")}`;
};
const sideName = (s) => (s === "B" ? "Black" : "White");
// a position independent of the FEN spelling: side to move + sorted pieces (K = king)
const posKey = (fen) => { const { side, board } = parseFen(fen);
  return side + ":" + Object.keys(board).map(Number).sort((a, b) => a - b).map((q) => `${board[q].col}${board[q].king ? "K" : ""}${q}`).join(","); };
const lossTone = (l) => (l == null ? "" : l >= 50 ? "text-bad font-semibold" : l >= 20 ? "text-warn font-semibold" : "");
const Lbl = ({ children }) => <div className="lbl mb-1.5 text-muted-foreground">{children}</div>;

// ---------------------------------------------------------------- page
export default function EngineTab() {
  const ui = useUI();
  const { data: info } = useQuery({ queryKey: ["engine-info"], queryFn: () => fetch("/api/engine/info").then((r) => r.json()), refetchInterval: 60000 });
  const [line, setLine] = useState({ fen: START, moves: [], fens: [START], label: "start position" });
  const [cur, setCur] = useState(0);
  // default: Black at the bottom (as in CheckerBoard); the choice is remembered
  const [flip, setFlipRaw] = useState(() => { try { return localStorage.getItem("dh-board-flip") !== "0"; } catch { return true; } });
  const setFlip = (x) => { setFlipRaw(x); try { localStorage.setItem("dh-board-flip", x ? "1" : "0"); } catch {} };
  // board design (remembered per browser)
  const [boardTheme, setThemeRaw] = useState(() => { try { return localStorage.getItem("dh-board-theme") || "garden"; } catch { return "garden"; } });
  const setBoardTheme = (x) => { setThemeRaw(x); try { localStorage.setItem("dh-board-theme", x); } catch {} };
  const [sel, setSel] = useState(null);
  const [tool, setTool] = useState("policy");
  const [edit, setEdit] = useState(null);           // board being edited {side, board}
  const [nets, setNets] = useState({ policy_file: "", policy_scale: "", value_file: "", compare: "", build: "avx512" });
  const [search, setSearch] = useState(null);       // last search task view
  const [suitePos, setSuitePos] = useState(null);   // selected test-suite position
  const [gameReq, setGameReq] = useState(null);     // game file + filter requested from another tab
  useEffect(() => { if (ui.engineReq) { setGameReq(ui.engineReq); setTool("game"); ui.clearEngineReq(); } }, [ui.engineReq]);
  const [game, setGame] = useState(null);           // last game-analysis task view
  const fen = line.fens[cur] || line.fen;
  const history = useMemo(() => {
    const h = new Map();
    line.fens.slice(0, cur + 1).forEach((f, i) => { const k = posKey(f); h.set(k, [...(h.get(k) || []), i]); });
    return h;
  }, [line, cur]);
  // plies of the line at which the position after move m occurred already (repetition)
  const repeats = useCallback((m) => (m?.child_fen ? history.get(posKey(m.child_fen)) || [] : []), [history]);
  const [game1, setGame1] = useState({ user: "B", mode: "top", active: false, last: null, thinking: false });
  const playing = tool === "play" && game1.active;

  // policy + static eval of the shown position: cached per position and net settings,
  // the neighbouring positions of the line are fetched ahead (instant stepping)
  const [ana, setAna] = useState(null), [ana2, setAna2] = useState(null), [anaTry, setAnaTry] = useState(0);
  const cache = useRef(new Map());
  const anaGet = useCallback((f, policy_file) => {
    const body = { fen: f, build: nets.build, value_file: nets.value_file || undefined, policy_scale: nets.policy_scale || undefined, policy_file };
    const key = JSON.stringify(body);
    if (!cache.current.has(key)) {
      if (cache.current.size > 3000) cache.current.clear();
      cache.current.set(key, fetch("/api/engine/analyze", { method: "POST", headers: { "Content-Type": "application/json", "X-DH": "1" }, body: JSON.stringify(body) })
        // an error is shown (not cached): e.g. a bucket-scheme net whose engine build is still being built
        .then((r) => r.json()).then((d) => (d.ok === false ? (cache.current.delete(key), { error: d.error || "the engine failed" }) : d))
        .catch(() => (cache.current.delete(key), { error: "no answer from the control server" })));
    }
    return cache.current.get(key);
  }, [nets.build, nets.value_file, nets.policy_scale]);
  useEffect(() => {
    if (edit) return;
    let live = true;
    const p1 = nets.policy_file || undefined, p2 = nets.compare ? (nets.compare === "embedded" ? undefined : nets.compare) : null;
    let retry;
    Promise.all([anaGet(fen, p1), p2 === null ? null : anaGet(fen, p2)]).then(([a, b]) => {
      if (!live) return;
      if (a?.error || b?.error) {   // shown, and asked again after 8 s (a build in progress finishes)
        setAna({ error: a?.error || b?.error }); setAna2(null);
        retry = setTimeout(() => setAnaTry((x) => x + 1), 8000);
        return;
      }
      setAna(a); setAna2(b);
      for (const k of [cur + 1, cur + 2, cur - 1]) if (line.fens[k]) anaGet(line.fens[k], p1);   // prefetch
    });
    return () => { live = false; clearTimeout(retry); };
  }, [fen, nets, edit, anaGet, anaTry]);

  // play a move from the shown position (keeps the rest of the line when it is the line's next move)
  // childFen (the analysis' position after the move, if known): shown at once, the server's replay
  // confirms it in the background and only replaces the line if it differs
  const play = useCallback(async (mv, childFen) => {
    const norm = mv.replace(/x/g, "-");
    if (line.moves[cur] && line.moves[cur] === norm) { setCur(cur + 1); return; }
    const moves = [...line.moves.slice(0, cur), norm];
    if (childFen) {
      setLine({ ...line, moves, fens: [...line.fens.slice(0, cur + 1), childFen] }); setCur(cur + 1); setGame(null);
    }
    const r = await api("/api/engine/replay", { fen: line.fen, moves });
    if (!r) { if (childFen) { setLine(line); setCur(cur); } return; }   // refused: back to the line before
    if (childFen && r.fens?.[cur + 1] === childFen) return;               // as shown already
    setLine({ ...line, ...r, label: line.label }); setCur(cur + 1); setGame(null);
  }, [line, cur]);
  // play mode: the nets answer when it is their turn (only at the end of the line);
  // one request per position, and its answer is only played if that position is still shown
  const asked = useRef(""), latest = useRef(fen);
  latest.current = playing && cur === line.moves.length ? fen : "";
  useEffect(() => {
    if (!playing || edit || cur !== line.moves.length) return;
    if (parseFen(fen).side === game1.user || asked.current === fen) return;
    asked.current = fen;
    setGame1((g) => ({ ...g, thinking: true }));
    (async () => {
      const r = await api("/api/engine/netmove", { fen, mode: game1.mode, build: nets.build, policy_file: nets.policy_file || undefined,
        value_file: nets.value_file || undefined, policy_scale: nets.policy_scale || undefined });
      setGame1((g) => ({ ...g, thinking: false, last: r?.move || g.last }));
      if (r?.move && latest.current === fen) play(r.move);
      else asked.current = "";
    })();
  }, [playing, edit, cur, line, fen, game1.user, game1.mode]);
  // "Net move": policy top move (captures: best value-net value), never back to a position of
  // the line; the analysis must belong to the shown position
  const netMove = useCallback(() => {
    if (!ana || posKey(ana.fen) !== posKey(fen)) return;
    if (!ana.moves.length) return toast.info("No legal moves: the side to move has lost.");
    // the net chosen under "distribution": value net -> the best child value, policy net (and
    // "both") -> the policy's top move; captures always by the value net
    const byValue = !ana.policy || nets.dist === "value";
    const score = (m) => (byValue ? m.value ?? -Infinity : m.prob);
    const order = [...ana.moves].sort((a, b) => score(b) - score(a));
    // only the side that is ahead avoids repetitions; the side behind may repeat (a draw is its
    // best defence). Ahead = static eval > 0 (with a capture on the board: the best
    // capture-resolved value, the static eval of a non-quiet position is not reliable)
    const own = ana.quiet ? ana.value : Math.max(...ana.moves.map((x) => x.value ?? -Infinity));
    if (!(own > 0)) return play(`${order[0].from}-${order[0].to}`);
    const m = order.find((x) => !repeats(x).length);
    if (!m) return toast.warning("Every legal move repeats a position of this line.");
    if (m !== order[0]) toast.message(`${order[0].move} would repeat ply ${repeats(order[0]).slice(-1)[0]}: played ${m.move} instead (ahead: ${fmtScore(own)})`);
    play(`${m.from}-${m.to}`);
  }, [ana, fen, repeats, play, nets.dist]);
  const loadGame = (g, label) => { setLine({ ...g, label: label || g.label }); setCur(0); setSel(null); setGame(null); setSearch(null); };

  const onSquare = (q) => {
    if (edit) {   // cycle empty -> black man -> black king -> white man -> white king
      const b = { ...edit.board }, p = b[q];
      const next = !p ? { col: "B", king: false } : p.col === "B" && !p.king ? { col: "B", king: true } : p.col === "B" ? { col: "W", king: false } : !p.king ? { col: "W", king: true } : null;
      if (next) b[q] = next; else delete b[q];
      setEdit({ ...edit, board: b });
      return;
    }
    const moves = ana?.moves || [];
    if (sel && moves.some((m) => m.from === sel && m.to === q)) { const m = moves.find((x) => x.from === sel && x.to === q); setSel(null); play(`${m.from}-${m.to}`, m.child_fen); return; }
    setSel(moves.some((m) => m.from === q) ? q : null);
  };

  // keyboard: arrows step through the line
  useEffect(() => {
    const f = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      if (e.key === "ArrowLeft") setCur((c) => Math.max(0, c - 1));
      else if (e.key === "ArrowRight") setCur((c) => Math.min(line.moves.length, c + 1));
      else if (e.key === "Home") setCur(0);
      else if (e.key === "End") setCur(line.moves.length);
      else if (e.key === "n" || e.key === "N") netMove();
      else return;
      e.preventDefault();
    };
    addEventListener("keydown", f);
    return () => removeEventListener("keydown", f);
  }, [line, netMove]);

  // arrows on the board for the active tool
  const arrows = useMemo(() => {
    if (tool === "play") return [];
    if (tool === "suite" && suitePos && posKey(suitePos.fen) === posKey(fen)) {
      const a = [];
      if (suitePos.best) a.push({ ...sq(suitePos.best), color: "rgb(var(--good))" });
      if (suitePos.played && suitePos.played !== suitePos.best && /\d/.test(suitePos.played)) a.push({ ...sq(suitePos.played), color: "rgb(var(--bad))", opacity: 0.6, dash: true });
      return a;
    }
    if (tool === "search" && search?.lines?.length && search.params?.fen === fen)
      return search.lines.slice(0, 3).map((l, i) => ({ ...sq(l.pv[0]), opacity: i === 0 ? 0.9 : 0.4, color: i === 0 ? "rgb(var(--good))" : "rgb(var(--primary))" }));
    if (tool === "game" && game) { const r = game.rows?.find((x) => x.fen === fen); return r?.best ? [{ ...sq(r.best), color: "rgb(var(--good))" }] : []; }
    if (tool === "policy" && ana?.moves?.length) {
      const useV = !ana.policy || nets.dist === "value";
      const vp = useV ? valueProbs(ana.moves, nets.vtemp || "20") : null;
      const pr = (m) => (useV ? vp[`${m.from}-${m.to}`] : m.prob) ?? 0;
      return [...ana.moves].sort((a, b) => pr(b) - pr(a)).slice(0, 3).filter((m) => pr(m) > 0.03)
        .map((m) => ({ from: m.from, to: m.to, opacity: 0.25 + 0.7 * pr(m), width: 6 + 8 * pr(m),
          color: repeats(m).length ? "rgb(var(--warn))" : useV ? "rgb(var(--good))" : undefined, dash: repeats(m).length > 0 }));
    }
    return [];
  }, [tool, search, game, ana, fen, nets.dist, nets.vtemp, repeats, suitePos]);
  const lastMove = cur > 0 ? sq(line.moves[cur - 1]) : null;
  const shownFen = edit ? toFen(edit.side, edit.board) : fen;
  const side = parseFen(shownFen).side;

  return (
    <div className="grid gap-[18px] lg:grid-cols-[minmax(0,540px)_minmax(0,1fr)]">
      {/* ---------------- board column */}
      <div className="flex min-w-0 flex-col gap-[18px]">
        <Card>
          <div className="mb-3 flex items-start justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="truncate text-base font-bold tracking-tight">{edit ? "Edit position" : line.label}</div>
              {(() => {   // one line (the board must not move): short text, the long form as tooltip
                const short = `${sideName(side)} to move${!edit && line.moves.length ? ` · ply ${cur}/${line.moves.length}` : ""}${!edit && ana && tool !== "play" ? ` · eval ${fmtScore(ana.value)}` : ""}`;
                const long = `${sideName(side)} to move${!edit && line.moves.length ? `, ply ${cur} of ${line.moves.length}` : ""}${!edit && ana && tool !== "play" ? `, static eval of the value net ${fmtScore(ana.value)} for the side to move` : ""}`;
                return <div className="truncate text-[13px] text-muted-foreground" title={long}>{short}</div>;
              })()}
            </div>
            <div className="flex shrink-0 gap-1">
              <NativeSelect title="board design" aria-label="board design" className="h-9 w-auto py-0 text-[13px]" value={boardTheme} onChange={(e) => setBoardTheme(e.target.value)}
                options={THEMES.map((t) => ({ value: t.id, label: t.label }))} />
              <Button size="icon" variant="outline" title="flip the board" onClick={() => setFlip(!flip)}><FlipVertical2 className="h-4 w-4" /></Button>
              <Button size="icon" variant={edit ? "default" : "outline"} title="edit the position" onClick={() => setEdit(edit ? null : { ...parseFen(fen) })}><Pencil className="h-4 w-4" /></Button>
              <Button size="icon" variant="outline" title="start position" onClick={() => loadGame({ fen: START, moves: [], fens: [START] }, "start position")}><RotateCcw className="h-4 w-4" /></Button>
            </div>
          </div>
          <div className="flex justify-center">
            <Board fen={shownFen} flip={flip} selected={sel} targets={sel ? (ana?.moves || []).filter((m) => m.from === sel).map((m) => m.to) : []}
              lastMove={edit ? null : lastMove} arrows={edit ? [] : arrows} onSquare={onSquare} editing={!!edit} theme={boardTheme} />
          </div>
          {edit ? (
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="text-[13px] text-muted-foreground">Click a square: empty → black man → black king → white man → white king.</span>
              <Choice size="sm" value={edit.side} onChange={(x) => setEdit({ ...edit, side: x })} options={[{ value: "B", label: "Black to move" }, { value: "W", label: "White to move" }]} />
              <span className="flex-1" />
              <Button size="sm" variant="outline" onClick={() => setEdit({ side: edit.side, board: {} })}>Clear</Button>
              <Button size="sm" variant="outline" onClick={() => setEdit(null)}>Cancel</Button>
              <Button size="sm" onClick={() => { const f = toFen(edit.side, edit.board); setEdit(null); loadGame({ fen: f, moves: [], fens: [f] }, "edited position"); }}>Use position</Button>
            </div>
          ) : (
            <div className="mt-3 flex items-center justify-center gap-1">
              <Button size="icon" variant="outline" onClick={() => setCur(0)} title="start (Home)"><ChevronFirst className="h-4 w-4" /></Button>
              <Button size="icon" variant="outline" onClick={() => setCur(Math.max(0, cur - 1))} title="back (←)"><ChevronLeft className="h-4 w-4" /></Button>
              <Button size="icon" variant="outline" onClick={() => setCur(Math.min(line.moves.length, cur + 1))} title="forward (→)"><ChevronRight className="h-4 w-4" /></Button>
              <Button size="icon" variant="outline" onClick={() => setCur(line.moves.length)} title="end (End)"><ChevronLast className="h-4 w-4" /></Button>
              <Button size="sm" className="ml-2" onClick={netMove} disabled={!ana || !ana.moves?.length}
                title={`${nets.dist === "value" ? "the value net's best move (highest child value)" : "the policy net's best move (captures: the value net's)"}, as chosen under 'distribution'; the side that is ahead (static eval > 0) never repeats a position of this line, the side behind may (key N)`}>
                <Play className="h-3.5 w-3.5" /> Net move</Button>
            </div>
          )}
          <FenBox fen={shownFen} onSet={async (f) => { const r = await api("/api/engine/replay", { fen: f, moves: [] }); if (r) loadGame(r, "position from FEN"); }} />
        </Card>
        <MoveList line={line} cur={cur} setCur={setCur} rows={game?.rows} />
      </div>

      {/* ---------------- tools column */}
      <div className="flex min-w-0 flex-col gap-[18px]">
        <Card>
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <Choice value={tool} onChange={setTool} options={[{ value: "policy", label: "Policy & eval" }, { value: "search", label: "Search" }, { value: "perft", label: "Perft" }, { value: "game", label: "Game analysis" }, { value: "suite", label: "Test suite" }, { value: "play", label: "Play" }]} />
            {info?.builds?.length > 1 && <Choice size="sm" value={nets.build} onChange={(x) => setNets({ ...nets, build: x })} options={info.builds.map((b) => ({ value: b, label: b.toUpperCase().replace("AVX512", "AVX-512") }))} />}
          </div>
          {tool === "policy" && <PolicyPanel ana={ana} ana2={ana2} info={info} nets={nets} setNets={setNets} play={play} repeats={repeats} />}
          {tool === "search" && <SearchPanel fen={fen} nets={nets} task={search} setTask={setSearch} play={play} />}
          {tool === "perft" && <PerftPanel fen={fen} build={nets.build} mem={info?.mem_available_mb} />}
          {tool === "play" && <PlayPanel info={info} nets={nets} setNets={setNets} g={game1} setG={setGame1} ana={ana} fen={fen} atEnd={cur === line.moves.length}
            newGame={(fromHere) => {
              const f = fromHere ? fen : START;
              loadGame({ fen: f, moves: [], fens: [f] }, fromHere ? "game from a position" : "game against the nets");
              asked.current = "";
              setGame1((g) => ({ ...g, active: true, last: null }));
              setFlip(game1.user === "B");
            }}
            takeBack={() => { asked.current = ""; const back = parseFen(fen).side === game1.user ? 2 : 1; setCur(Math.max(0, cur - back)); }} />}
          {tool === "suite" && <SuitePanel fen={fen} played={line.moves[cur]} sel={suitePos} setSel={setSuitePos} build={nets.build}
            load={(p) => { setSuitePos(p); loadGame({ fen: p.fen, moves: [], fens: [p.fen] }, p.source); }} />}
          {tool === "game" && <GamePanel req={gameReq} info={info} line={line} loadGame={loadGame} nets={nets} task={game} setTask={setGame} setCur={setCur} cur={cur} />}
        </Card>
      </div>
    </div>
  );
}

function FenBox({ fen, onSet }) {
  const [v, setV] = useState(fen);
  useEffect(() => setV(fen), [fen]);
  return (
    <div className="mt-3 flex gap-2">
      <Input className="h-8 font-mono text-[12px]" value={v} onChange={(e) => setV(e.target.value)} onKeyDown={(e) => e.key === "Enter" && onSet(v.trim())} spellCheck={false} />
      <Button size="sm" variant="outline" disabled={v.trim() === fen} onClick={() => onSet(v.trim())}>Set FEN</Button>
    </div>
  );
}

function MoveList({ line, cur, setCur, rows }) {
  if (!line.moves.length) return null;
  const byPly = Object.fromEntries((rows || []).map((r) => [r.ply, r]));
  const firstBlack = parseFen(line.fen).side === "B";
  const cells = line.moves.map((m, i) => ({ m, i }));
  const pairs = [];
  let k = firstBlack ? 0 : -1;
  for (let j = 0; j < cells.length; ) {
    const row = [];
    if (k < 0) { row.push(null); row.push(cells[j++]); k = 0; }
    else { row.push(cells[j++]); if (j < cells.length) row.push(cells[j++]); }
    pairs.push(row);
  }
  return (
    <Card>
      <CardTitle right={rows ? <span className="text-xs text-muted-foreground"><span className="text-warn font-semibold">≥ 20</span> · <span className="text-bad font-semibold">≥ 50</span> worse than the best move</span> : null}>Moves</CardTitle>
      <div className="grid max-h-[300px] grid-cols-[2.5rem_1fr_1fr] gap-x-1 overflow-y-auto text-[13.5px] tnum">
        {pairs.map((p, r) => [
          <div key={"n" + r} className="py-0.5 text-right text-muted-foreground">{r + 1}.</div>,
          ...[0, 1].map((c) => {
            const x = p[c];
            if (!x) return <div key={`${r}${c}`} />;
            const a = byPly[x.i];
            return (
              <button key={`${r}${c}`} onClick={() => setCur(x.i + 1)} title={a?.best && a.best !== x.m ? `best ${a.best} (${fmtScore(a.score)})` : undefined}
                className={cn("rounded px-1.5 py-0.5 text-left font-mono hover:bg-muted", cur === x.i + 1 && "bg-primary/15", lossTone(a?.loss))}>
                {x.m}{a?.loss >= 20 ? (a.loss >= 50 ? " ??" : " ?") : ""}
              </button>
            );
          }),
        ])}
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------- policy
// value-net distribution: softmax(value after the move / T) over the legal moves
export function valueProbs(moves, T) {
  if (!moves?.length || moves[0].value == null) return {};
  const mx = Math.max(...moves.map((m) => m.value)), t = Math.max(1, +T || 20);
  const e = moves.map((m) => Math.exp((m.value - mx) / t)), z = e.reduce((a, b) => a + b, 0);
  return Object.fromEntries(moves.map((m, k) => [`${m.from}-${m.to}`, e[k] / z]));
}

function PolicyPanel({ ana, ana2, info, nets, setNets, play, repeats = () => [] }) {
  const pol = (info?.nets || []).filter((x) => x.kind === "policy"), val = (info?.nets || []).filter((x) => x.kind === "value");
  const opt = (l) => [{ value: "", label: "embedded net" }, ...l.map((x) => ({ value: x.file, label: x.file }))];
  const p2 = Object.fromEntries((ana2?.moves || []).map((m) => [`${m.from}-${m.to}`, m.prob]));
  const dist = ana?.policy ? nets.dist || "policy" : "value";      // captures: only the value net
  const T = nets.vtemp || "20";
  const vp = valueProbs(ana?.moves, T);
  const key = (m) => `${m.from}-${m.to}`;
  const pp = (m) => (dist === "value" ? vp[key(m)] ?? 0 : m.prob ?? 0);   // the distribution the rows are sorted by
  const moves = [...(ana?.moves || [])].sort((a, b) => pp(b) - pp(a));
  const pct = (x) => `${(100 * (x ?? 0)).toFixed(1)} %`;
  return (
    <div>
      <div className="mb-4 grid gap-3 sm:grid-cols-2">
        <div><Lbl>policy net</Lbl><NativeSelect value={nets.policy_file} onChange={(e) => setNets({ ...nets, policy_file: e.target.value })} options={opt(pol)} /></div>
        <div><Lbl>compare with</Lbl><NativeSelect value={nets.compare} onChange={(e) => setNets({ ...nets, compare: e.target.value })} options={[{ value: "", label: "no comparison" }, { value: "embedded", label: "embedded net" }, ...pol.map((x) => ({ value: x.file, label: x.file }))]} /></div>
        <div title="logits x scale before the softmax: larger = sharper. The labels were softmax(score / 20), so a scale s acts like a temperature of about 20 / s (2.24: about 9)">
          <Lbl>policy scale{ana?.policy_scale ? <span className="ml-1 font-normal normal-case tracking-normal">(≈ T {(20 / (+nets.policy_scale || ana.policy_scale)).toFixed(1)})</span> : null}</Lbl>
          <Input value={nets.policy_scale} placeholder={`default (${ana?.policy_scale ?? "2.24"})`} onChange={(e) => setNets({ ...nets, policy_scale: e.target.value })} /></div>
        <div><Lbl>value net</Lbl><NativeSelect value={nets.value_file} onChange={(e) => setNets({ ...nets, value_file: e.target.value })} options={opt(val)} /></div>
        <div><Lbl>distribution</Lbl><Choice size="sm" value={dist} onChange={(x) => setNets({ ...nets, dist: x })}
          options={[{ value: "policy", label: "policy net" }, { value: "value", label: "value net" }, { value: "both", label: "both" }]} /></div>
        <div className={cn(dist === "policy" && "opacity-50")} title={dist === "policy" ? "applies to the value-net distribution: choose 'value net' or 'both' to see it" : undefined}>
          <Lbl>value-net temperature T{dist === "policy" && <span className="ml-1 font-normal normal-case tracking-normal">(value-net distribution only)</span>}</Lbl>
          <Choice size="sm" value={T} onChange={(x) => setNets({ ...nets, vtemp: x })} options={["5", "10", "20", "50", "100"]} /></div>
      </div>
      {ana?.error ? <p className="text-sm text-bad">{ana.error}</p> : !ana ? <p className="text-sm text-muted-foreground">evaluating…</p> : (
        <>
          <div className="mb-3 flex flex-wrap gap-x-6 gap-y-1 text-sm">
            <span><span className="lbl text-muted-foreground">static eval</span> <b className="tnum">{fmtScore(ana.value)}</b> <span className="text-muted-foreground">for {sideName(ana.side)}{ana.quiet ? "" : " (not quiet: a capture is pending)"}</span></span>
            <span><span className="lbl text-muted-foreground">legal moves</span> <b>{ana.moves.length}</b></span>
          </div>
          {!ana.moves.length ? <p className="text-sm text-muted-foreground">No legal moves: the side to move has lost.</p> : (
            <div className="space-y-1">
              {!ana.policy && <p className="mb-2 text-[13px] text-muted-foreground">A capture is mandatory here: the search does not use the policy net for captures; the value net's view of the captures is shown.</p>}
              {moves.map((m) => {
                const v = vp[key(m)], showP = dist !== "value", showV = dist !== "policy";
                return (
                  <button key={m.move} onClick={() => play(key(m), m.child_fen)} className="grid w-full grid-cols-[4.5rem_1fr_4.8rem_6.5rem_5.5rem] items-center gap-3 rounded-md max-md:min-h-[44px] max-md:grid-cols-[3.4rem_minmax(48px,1fr)_3.6rem_4.9rem_auto] max-md:gap-2 px-2 py-1 text-left text-[13.5px] tnum hover:bg-muted" title="play this move">
                    <span className="font-mono font-semibold">{m.move}</span>
                    <span className="relative h-4">
                      {showP && <span className={cn("absolute left-0 rounded-sm grad", showV ? "inset-y-0 bottom-[7px]" : "inset-y-0")} style={{ width: `${Math.max(0.5, 100 * (m.prob ?? 0))}%` }} />}
                      {showV && <span className={cn("absolute left-0 rounded-sm bg-good", showP ? "bottom-0 h-[5px]" : "inset-y-0")} style={{ width: `${Math.max(0.5, 100 * (v ?? 0))}%` }} />}
                      {ana2 && showP && <span className="absolute -bottom-1.5 left-0 h-1 rounded-sm bg-warn" style={{ width: `${Math.max(0.5, 100 * (p2[key(m)] ?? 0))}%` }} />}
                    </span>
                    <span className="text-right font-semibold">
                      {showP && pct(m.prob)}
                      {showV && <span className={cn("block", showP && "text-[11px] font-normal text-good")}>{pct(v)}</span>}
                      {ana2 && showP && <span className="block text-[11px] font-normal text-warn">{pct(p2[key(m)])}</span>}
                    </span>
                    <span className="text-right text-xs text-muted-foreground">
                      {showP && m.logit != null && <span className="block">logit {m.logit.toFixed(2)}</span>}
                      {showV && <span className="block" title={m.child_quiet ? "value net after the move" : `the opponent must capture: value after the captures (plain net: ${fmtScore(m.value_raw)})`}>
                        value {fmtScore(m.value)}{!m.child_quiet && <span className="ml-1 text-warn">⚡</span>}</span>}
                    </span>
                    <span className="whitespace-nowrap text-right text-[11.5px] font-semibold text-warn"
                      title={repeats(m).length ? `the position after this move already occurred at ply ${repeats(m).join(", ")} of this line` : undefined}>
                      {repeats(m).length > 0 && <>↺ ply {repeats(m)[repeats(m).length - 1]}{repeats(m).length > 1 ? ` (${repeats(m).length + 1}×)` : ""}</>}
                    </span>
                  </button>
                );
              })}
              <p className="pt-2 text-xs text-muted-foreground">
                {dist !== "value" && "Policy: softmax(logit) over the legal moves with the policy scale; the order the search tries them in. "}
                {dist !== "policy" && `Value net (green): value after the move for the side to move, softmax(value / T) with T = ${T}; ⚡ = the opponent must capture, the captures are resolved first (best capture each time) and the quiet position is evaluated. `}
                ↺ = the move leads back to a position of this line (repetition, dashed arrow). Click a move to play it.{ana2 ? " Orange: the comparison policy net." : ""}</p>
            </div>
          )}
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- tasks (search / perft / game)
function useTask(task, setTask, ms = 400) {
  const id = task?.id, running = task?.state === "running";
  useEffect(() => {
    if (!id || !running) return;
    const t = setInterval(async () => { const r = await fetch(`/api/engine/task?id=${id}`).then((x) => x.json()).catch(() => null); if (r && !r.error) setTask(r); }, ms);
    return () => clearInterval(t);
  }, [id, running]);
}
const start = async (path, body, setTask) => { const r = await api(path, body); if (r?.id) setTask({ id: r.id, state: "running", params: body }); };
const stopTask = (task) => task?.id && api("/api/engine/stop", { id: task.id });

function SearchPanel({ fen, nets, task, setTask, play }) {
  const [p, setP] = useState({ ms: "2000", multipv: "1", threads: "8", depth: "", nodes: "" });
  useTask(task, setTask);
  const running = task?.state === "running";
  const stale = task && task.params?.fen !== fen;
  const go = () => start("/api/engine/search", { fen, ...p, multipv: p.multipv === "all" ? 40 : p.multipv, build: nets.build, policy_file: nets.policy_file || undefined, value_file: nets.value_file || undefined, policy_scale: nets.policy_scale || undefined }, setTask);
  const L = task?.lines || [], top = L[0];
  return (
    <div>
      <div className="mb-4 grid gap-3">
        <div><Lbl>time</Lbl><Choice size="sm" value={p.ms} onChange={(x) => setP({ ...p, ms: x })} options={[["500", "0.5 s"], ["1000", "1 s"], ["2000", "2 s"], ["5000", "5 s"], ["10000", "10 s"], ["30000", "30 s"], ["60000", "1 min"], ["300000", "5 min"]].map(([v, l]) => ({ value: v, label: l }))} /></div>
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <div><Lbl>lines (multipv)</Lbl><Choice size="sm" value={p.multipv} onChange={(x) => setP({ ...p, multipv: x })} options={["1", "3", "5", "all"]} /></div>
          <div><Lbl>threads</Lbl><Choice size="sm" value={p.threads} onChange={(x) => setP({ ...p, threads: x })} options={["1", "4", "8", "16"]} /></div>
          <div><Lbl>depth limit</Lbl><Input className="h-8 w-24" placeholder="none" value={p.depth} onChange={(e) => setP({ ...p, depth: e.target.value })} /></div>
          <div><Lbl>node limit</Lbl><Input className="h-8 w-32" placeholder="none" value={p.nodes} onChange={(e) => setP({ ...p, nodes: e.target.value })} /></div>
        </div>
      </div>
      <div className="mb-4 flex items-center gap-2">
        {running ? <Button variant="outline" onClick={() => stopTask(task)}><Square className="h-4 w-4" /> Stop</Button> : <Button onClick={go}><Play className="h-4 w-4" /> Search this position</Button>}
        {top && !stale && !running && <Button variant="outline" onClick={() => play(top.pv[0])}>Play {top.pv[0]}</Button>}
        {stale && <span className="text-xs text-muted-foreground">(result of another position)</span>}
        {task?.error && <span className="text-sm text-bad">{task.error}</span>}
      </div>
      {top && (
        <>
          <div className="mb-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[["depth", top.depth], ["nodes", big(top.nodes)], ["speed", `${big(top.nps)}/s`], ["time", `${top.time.toFixed(1)} s`]].map(([k, v]) => (
              <div key={k} className="rounded-lg border bg-muted px-3 py-2"><div className="lbl text-muted-foreground">{k}</div><div className="tnum text-lg font-bold">{v}</div></div>))}
          </div>
          <div className="space-y-1.5">
            {L.map((l) => (
              <div key={l.multipv} className="grid grid-cols-[1.5rem_5.5rem_1fr] items-baseline gap-2 rounded-md border px-2.5 py-1.5 text-[13px]">
                <span className="text-muted-foreground">{l.multipv}</span>
                <span className={cn("tnum font-bold", l.score > 0 ? "text-good" : l.score < 0 ? "text-bad" : "")}>{fmtScore(l.score)}</span>
                <span className="min-w-0 font-mono text-[12.5px] [overflow-wrap:anywhere]">
                  <button className="font-semibold text-primary hover:underline" onClick={() => play(l.pv[0])} disabled={stale}>{l.pv[0]}</button> {l.pv.slice(1).join(" ")}
                </span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted-foreground">Scores from the side to move. {running ? "Searching…" : `Finished after ${task.elapsed?.toFixed(1)} s.`}</p>
          {task.history?.length > 3 && (
            <div className="mt-3 h-[150px]">
              <ResponsiveContainer>
                <ComposedChart data={task.history.map((h) => ({ x: h.depth, y: Math.max(-600, Math.min(600, h.score)) }))} margin={{ top: 6, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} allowDecimals={false} tickLine={false} />
                  <YAxis width={44} tickLine={false} axisLine={false} />
                  <Tooltip labelFormatter={(x) => `depth ${x}`} formatter={(v) => [v, "score"]} contentStyle={{ background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5 }} />
                  <Line dataKey="y" stroke="rgb(var(--primary))" strokeWidth={2} dot={false} isAnimationActive={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function PerftPanel({ fen, build, mem }) {
  const [p, setP] = useState({ depth: "10", threads: "8", hash: "512", divide: true, iterative: true });
  const [task, setTask] = useState(null);
  useTask(task, setTask, 300);
  const running = task?.state === "running", r = task?.result;
  const total = (task?.divide || []).reduce((s, d) => s + d.nodes, 0);
  return (
    <div>
      <div className="mb-4 flex flex-wrap items-end gap-x-6 gap-y-3">
        <div><Lbl>depth</Lbl><NativeSelect className="h-8 w-24" value={p.depth} onChange={(e) => setP({ ...p, depth: e.target.value })} options={Array.from({ length: 40 }, (_, i) => String(i + 1))} /></div>
        <div><Lbl>threads</Lbl><Choice size="sm" value={p.threads} onChange={(x) => setP({ ...p, threads: x })} options={["1", "4", "8", "16"]} /></div>
        <div><Lbl>hash (MB){mem ? <span className="ml-1 font-normal normal-case tracking-normal">· {n(mem)} MB free now</span> : null}</Lbl>
          <Choice size="sm" value={p.hash} onChange={(x) => setP({ ...p, hash: x })}
            options={["0", "128", "512", "1024", "2048", "4096", "8192"].map((v) => {
              const tight = mem && +v > 0.6 * mem;   // close to the free memory: much slower (measured)
              return { value: v, label: tight ? <span className="text-warn">{v}</span> : v,
                title: tight ? `more than 60 % of the free memory (${n(mem)} MB): perft gets much slower or runs out of memory` : undefined };
            })} /></div>
        <label className="flex items-center gap-2 pb-1.5 text-[13px]"><Checkbox checked={p.divide} onCheckedChange={(x) => setP({ ...p, divide: !!x })} /> count per root move</label>
        <label className="flex items-center gap-2 pb-1.5 text-[13px]" title="counts depth 1, 2, … in turn and shows each result (costs about 30–50 % more time in total)"><Checkbox checked={p.iterative} onCheckedChange={(x) => setP({ ...p, iterative: !!x })} /> depth by depth (progress)</label>
      </div>
      <div className="mb-4 flex items-center gap-2">
        {running ? <Button variant="outline" onClick={() => stopTask(task)}><Square className="h-4 w-4" /> Stop</Button> : <Button onClick={() => start("/api/engine/perft", { fen, ...p, build }, setTask)}><Play className="h-4 w-4" /> Run perft</Button>}
        {running && <span className="text-sm text-muted-foreground">counting{task.params?.iterative && task.depths?.length ? ` depth ${task.depths.length + 1} of ${task.params.depth}` : ""}… {task.elapsed ? `${task.elapsed.toFixed(0)} s` : ""}</span>}
        {task?.error && <span className="text-sm text-bad">{task.error}</span>}
      </div>
      {task?.depths?.length > 1 && (
        <div className="mb-4 max-h-[260px] overflow-y-auto rounded-lg border">
          <table className="w-full border-separate border-spacing-0 text-[13px] tnum">
            <thead><tr>{["depth", "leaf nodes", "time", "speed"].map((h, i) => <th key={h} className={`sticky top-0 border-b bg-muted px-3 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground ${i ? "text-right" : "text-left"}`}>{h}</th>)}</tr></thead>
            <tbody>
              {task.depths.map((d) => (
                <tr key={d.depth}>
                  <td className="border-b px-3 py-1">{d.depth}</td>
                  <td className="border-b px-3 py-1 text-right font-semibold">{n(d.nodes)}</td>
                  <td className="border-b px-3 py-1 text-right">{(d.ms / 1000).toFixed(2)} s</td>
                  <td className="border-b px-3 py-1 text-right text-muted-foreground">{big(d.nps)}/s</td>
                </tr>
              ))}
              {running && <tr><td className="px-3 py-1 text-muted-foreground" colSpan={4}>depth {task.depths.length + 1} …</td></tr>}
            </tbody>
          </table>
        </div>
      )}
      {r && (
        <div className="mb-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[["depth", r.depth], ["leaf nodes", n(r.nodes)], ["time", `${(r.ms / 1000).toFixed(2)} s`], ["speed", `${big(r.nps)}/s`]].map(([k, v]) => (
            <div key={k} className="rounded-lg border bg-muted px-3 py-2"><div className="lbl text-muted-foreground">{k}</div><div className="tnum text-lg font-bold">{v}</div></div>))}
        </div>
      )}
      {task?.divide?.length > 0 && (
        <div className="space-y-1">
          {[...task.divide].sort((a, b) => b.nodes - a.nodes).map((d) => (
            <div key={d.move} className="grid grid-cols-[4.5rem_1fr_9rem] items-center gap-3 text-[13px] tnum">
              <span className="font-mono font-semibold">{d.move}</span>
              <span className="h-2.5"><span className="block h-full rounded-sm grad" style={{ width: `${(100 * d.nodes) / Math.max(...task.divide.map((x) => x.nodes))}%` }} /></span>
              <span className="text-right">{n(d.nodes)}</span>
            </div>
          ))}
          {r && total !== r.nodes && <p className="text-xs text-bad">sum of the root moves {n(total)} ≠ total {n(r.nodes)}</p>}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- game analysis
function GamePanel({ req, info, line, loadGame, nets, task, setTask, setCur, cur }) {
  const sources = info?.sources || [];
  const [src, setSrc] = useState("");
  const [q, setQ] = useState("");
  const [paste, setPaste] = useState("");
  const [p, setP] = useState({ ms: "1000", threads: "8" });
  const [outcome, setOutcome] = useState("");   // SPRT game files: "", "lost", "won", "draw" (engine 1)
  useEffect(() => { if (!src && sources.length) setSrc(sources[0].path); }, [sources.length]);
  useEffect(() => { if (req?.games) { setSrc(req.games); setOutcome(req.filter || ""); } }, [req?.t]);
  const isGames = src.endsWith(".games");
  const { data: games } = useQuery({ queryKey: ["engine-games", src], queryFn: () => fetch(`/api/engine/games?src=${encodeURIComponent(src)}`).then((r) => r.json()), enabled: !!src });
  useTask(task, setTask, 800);
  const running = task?.state === "running";
  const rows = task?.rows || [];
  const shown = (Array.isArray(games) ? games : []).filter((g) => !isGames || !outcome || g.outcome === outcome).filter((g) => !q || `${g.label} ${g.result} ${g.event} ${g.i + 1}`.toLowerCase().includes(q.toLowerCase()));
  const open = async (i) => { const g = await api(`/api/engine/game?src=${encodeURIComponent(src)}&i=${i}`); if (g) loadGame(g, `${g.label} · ${g.result}`); };
  const fromText = async () => { const g = await api("/api/engine/parse", { text: paste }); if (g) { loadGame(g); setPaste(""); } };
  // per side: average loss, inaccuracies (>= 20) and blunders (>= 50)
  const stats = ["B", "W"].map((s) => {
    const r = rows.filter((x) => x.side === s && x.loss != null);
    return { s, n: r.length, avg: r.length ? r.reduce((a, x) => a + Math.min(500, Math.max(0, x.loss)), 0) / r.length : 0, inacc: r.filter((x) => x.loss >= 20 && x.loss < 50).length, blund: r.filter((x) => x.loss >= 50).length };
  });
  const chart = rows.filter((r) => r.black != null).map((r) => ({ x: r.ply, y: Math.max(-500, Math.min(500, r.black)) }));
  return (
    <div>
      <div className="mb-3 grid gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div><Lbl>game file</Lbl><NativeSelect value={src} onChange={(e) => setSrc(e.target.value)} options={sources.map((s) => ({ value: s.path, label: `${s.name} (${s.dir})` }))} /></div>
        <div><Lbl>search</Lbl><Input value={q} placeholder="player, result, number" onChange={(e) => setQ(e.target.value)} /></div>
      </div>
      {isGames && <div className="mb-3"><Lbl>SPRT games (engine 1 = the tested change)</Lbl>
        <Choice size="sm" value={outcome} onChange={setOutcome} options={[{ value: "", label: "all" }, { value: "lost", label: "engine 1 lost" },
          { value: "won", label: "engine 1 won" }, { value: "draw", label: "draws" }]} /></div>}
      <div className="mb-4 max-h-[220px] overflow-y-auto rounded-lg border">
        <table className="w-full border-separate border-spacing-0 text-[13px] tnum">
          <tbody>
            {shown.slice(0, 300).map((g) => (
              <tr key={g.i} className="cursor-pointer hover:bg-primary/[.05]" onClick={() => open(g.i)}>
                <td className="border-b px-2.5 py-1.5 text-muted-foreground">{g.i + 1}</td>
                <td className="border-b px-2.5 py-1.5 font-semibold">{g.label}</td>
                <td className="border-b px-2.5 py-1.5">{g.result}</td>
                <td className="border-b px-2.5 py-1.5 text-right text-muted-foreground">{g.plies} plies</td>
              </tr>
            ))}
            {!shown.length && <tr><td className="px-2.5 py-3 text-muted-foreground">no games</td></tr>}
          </tbody>
        </table>
      </div>
      <Lbl>or paste a game (PDN), a move list or a FEN</Lbl>
      <div className="mb-5 flex gap-2">
        <textarea className="h-16 w-full min-w-0 rounded-md border bg-muted px-2.5 py-1.5 font-mono text-[12px] focus:border-primary focus:bg-card focus:outline-none" value={paste} onChange={(e) => setPaste(e.target.value)} placeholder="1. 11-15 23-19 2. 8-11 22-17 …" />
        <Button variant="outline" onClick={fromText} disabled={!paste.trim()}><ClipboardPaste className="h-4 w-4" /> Load</Button>
      </div>

      <div className="border-t pt-4">
        <div className="mb-3 flex flex-wrap items-end gap-x-6 gap-y-3">
          <div><Lbl>time per position</Lbl><Choice size="sm" value={p.ms} onChange={(x) => setP({ ...p, ms: x })} options={[["250", "0.25 s"], ["500", "0.5 s"], ["1000", "1 s"], ["3000", "3 s"], ["10000", "10 s"]].map(([v, l]) => ({ value: v, label: l }))} /></div>
          <div><Lbl>threads</Lbl><Choice size="sm" value={p.threads} onChange={(x) => setP({ ...p, threads: x })} options={["1", "4", "8", "16"]} /></div>
        </div>
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {running ? <Button variant="outline" onClick={() => stopTask(task)}><Square className="h-4 w-4" /> Stop</Button>
            : <Button disabled={!line.moves.length} onClick={() => start("/api/engine/game", { fen: line.fen, moves: line.moves, ...p, build: nets.build, policy_file: nets.policy_file || undefined, value_file: nets.value_file || undefined }, setTask)}><Play className="h-4 w-4" /> Analyze the game on the board</Button>}
          <span className="text-[13px] text-muted-foreground">{line.moves.length ? `${line.moves.length} plies · about ${Math.ceil(((line.moves.length + 1) * (+p.ms + 250)) / 60000)} min` : "load a game first"}</span>
        </div>
        {task && <Bar value={(100 * rows.length) / ((task.params?.plies ?? line.moves.length) + 1)} />}
        {task?.error && <p className="mt-2 text-sm text-bad">{task.error}</p>}
        {chart.length > 1 && (
          <>
            <div className="mt-4 h-[200px]">
              <ResponsiveContainer>
                <ComposedChart data={chart} margin={{ top: 6, right: 8, left: 0, bottom: 0 }} onClick={(e) => e?.activeLabel != null && setCur(+e.activeLabel)}>
                  <defs><linearGradient id="evalfill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="rgb(var(--primary))" stopOpacity={0.3} /><stop offset="100%" stopColor="rgb(var(--primary))" stopOpacity={0.02} /></linearGradient></defs>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} allowDecimals={false} tickLine={false} />
                  <YAxis width={44} domain={[-500, 500]} ticks={[-500, -250, 0, 250, 500]} tickLine={false} axisLine={false} />
                  <ReferenceLine y={0} stroke="rgb(var(--muted-fg))" strokeOpacity={0.6} />
                  <ReferenceLine x={cur} stroke="rgb(var(--warn))" strokeWidth={2} />
                  <Tooltip labelFormatter={(x) => `ply ${x}`} formatter={(v) => [fmtScore(v), "for Black"]} contentStyle={{ background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5 }} />
                  <Area dataKey="y" type="monotone" stroke="rgb(var(--primary))" strokeWidth={2} fill="url(#evalfill)" isAnimationActive={false} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-xs text-muted-foreground">Score for Black (moves first), clipped to ±500. Click the chart to jump to a position; the best move is drawn on the board.</p>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              {stats.map((s) => (
                <div key={s.s} className="rounded-lg border bg-muted px-3 py-2 text-[13px]">
                  <div className="lbl mb-1 text-muted-foreground">{sideName(s.s)}</div>
                  <span className="tnum"><b>{s.avg.toFixed(1)}</b> average loss · <span className="text-warn font-semibold">{s.inacc}</span> inaccuracies · <span className="text-bad font-semibold">{s.blund}</span> blunders</span>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- play against the nets
function PlayPanel({ info, nets, setNets, g, setG, ana, fen, atEnd, newGame, takeBack }) {
  const pol = (info?.nets || []).filter((x) => x.kind === "policy"), val = (info?.nets || []).filter((x) => x.kind === "value");
  const opt = (l) => [{ value: "", label: "embedded net" }, ...l.map((x) => ({ value: x.file, label: x.file }))];
  const toMove = parseFen(fen).side;
  const over = ana && ana.fen && ana.moves.length === 0;
  const status = !g.active ? "Start a game." : over ? `${sideName(toMove === "B" ? "W" : "B")} wins (${sideName(toMove)} cannot move).`
    : !atEnd ? "You are looking at an earlier position: step to the end, or move here to continue from it."
    : toMove === g.user ? "Your move." : g.thinking ? "The net is choosing…" : "The net's move.";
  return (
    <div>
      <p className="mb-4 text-[13px] text-muted-foreground">No search: in quiet positions the policy net picks the move, for captures the value net picks the capture after which the opponent's position looks worst. Probabilities and evals stay hidden while you play.</p>
      <div className="mb-4 grid gap-3 sm:grid-cols-2">
        <div><Lbl>you play</Lbl><Choice value={g.user} onChange={(x) => setG({ ...g, user: x })} options={[{ value: "B", label: "Black (moves first)" }, { value: "W", label: "White" }]} /></div>
        <div><Lbl>net plays</Lbl><Choice value={g.mode} onChange={(x) => setG({ ...g, mode: x })} options={[{ value: "top", label: "its top move" }, { value: "sample", label: "sampled", hint: "random by its probabilities" }]} /></div>
        <div><Lbl>policy net</Lbl><NativeSelect value={nets.policy_file} onChange={(e) => setNets({ ...nets, policy_file: e.target.value })} options={opt(pol)} /></div>
        <div><Lbl>value net (captures)</Lbl><NativeSelect value={nets.value_file} onChange={(e) => setNets({ ...nets, value_file: e.target.value })} options={opt(val)} /></div>
      </div>
      <div className="mb-4 flex flex-wrap gap-2">
        <Button onClick={() => newGame(false)}><Play className="h-4 w-4" /> New game</Button>
        <Button variant="outline" onClick={() => newGame(true)}>Start from this position</Button>
        {g.active && <Button variant="outline" onClick={takeBack}>Take back</Button>}
        {g.active && <Button variant="outline" onClick={() => setG({ ...g, active: false })}>End game</Button>}
      </div>
      <div className={cn("rounded-lg border px-4 py-3 text-sm", over ? "border-primary bg-primary/10 font-semibold" : "bg-muted")}>
        {status}{g.active && g.last && !over ? <span className="text-muted-foreground"> Last net move: <b className="font-mono text-foreground">{g.last}</b></span> : null}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- test suites
function SuitePanel({ fen, played, sel, setSel, load, build }) {
  const { data: files } = useQuery({ queryKey: ["suites"], queryFn: () => fetch("/api/engine/suites").then((r) => r.json()), refetchInterval: 30000 });
  const [file, setFile] = useState("");
  // default: mid_tune.suite (>= 11 pieces, beyond the endgame databases), else the last file
  useEffect(() => { if (!file && files?.length) setFile((files.find((f) => f.name === "mid_tune.suite") || files[files.length - 1]).path); }, [files?.length]);
  const { data: suite, refetch } = useQuery({ queryKey: ["suite", file], queryFn: () => fetch(`/api/engine/suite?file=${encodeURIComponent(file)}`).then((r) => r.json()), enabled: !!file });
  const [note, setNote] = useState("");
  const [task, setTask] = useState(null);
  useTask(task, setTask, 1000);
  useEffect(() => { if (task?.state === "done") refetch(); }, [task?.state]);
  const add = () => start("/api/engine/suite_add", { fen, note, played: played || "", build, ms: 15000, threads: 8 }, setTask);
  const P = suite?.positions || [], runs = suite?.runs || [];
  const cur = sel && P.find((p) => p.fen === sel.fen && p.source === sel.source);
  const progress = task?.state === "running" ? Math.min(100, (100 * (task.elapsed || 0)) / 16) : 0;
  return (
    <div>
      <div className="mb-4 rounded-lg border bg-muted px-3.5 py-3">
        <Lbl>add the position on the board</Lbl>
        <div className="flex flex-wrap items-center gap-2">
          <Input className="h-8 w-64" placeholder="note (e.g. lost endgame vs Kingsrow)" value={note} onChange={(e) => setNote(e.target.value)} />
          <Button size="sm" onClick={add} disabled={task?.state === "running"}><Play className="h-3.5 w-3.5" /> Add with a 15 s reference search</Button>
          {task?.state === "running" && <Button size="sm" variant="outline" onClick={() => stopTask(task)}><Square className="h-3.5 w-3.5" /> Stop</Button>}
        </div>
        {task?.state === "running" && <Bar value={progress} className="mt-2" thin />}
        {task?.state === "done" && task.result && <p className="mt-2 text-[13px] text-good">Added to {task.result.file}: best {task.result.best} ({fmtScore(task.result.score)}, depth {task.result.depth}).</p>}
        {task?.error && <p className="mt-2 text-[13px] text-bad">{task.error}</p>}
        <p className="mt-1.5 text-xs text-muted-foreground">All legal moves are searched (8 threads) and the position is appended to user.suite with the reference scores{played ? `; the move played next in this line (${played}) is stored as the game move` : ""}.</p>
      </div>
      <div className="mb-3 flex flex-wrap items-end gap-3">
        <div className="min-w-[220px] flex-1"><Lbl>suite</Lbl><NativeSelect value={file} onChange={(e) => { setFile(e.target.value); setSel(null); }}
          options={(files || []).map((f) => ({ value: f.path, label: `${f.name} (${f.positions} positions)` }))} /></div>
      </div>
      <div className="mb-4 max-h-[260px] overflow-y-auto rounded-lg border">
        <table className="w-full border-separate border-spacing-0 text-[13px] tnum">
          <thead><tr>{["#", "position", "game move", "best", "gap"].map((h, i) => <th key={h} className={`sticky top-0 border-b bg-muted px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground ${i > 1 ? "text-right" : "text-left"}`}>{h}</th>)}</tr></thead>
          <tbody>
            {P.map((p) => (
              <tr key={p.i} onClick={() => load(p)} className={cn("cursor-pointer hover:bg-primary/[.05]", cur?.i === p.i && "bg-primary/10")}>
                <td className="border-b px-2.5 py-1.5 text-muted-foreground">{p.i + 1}</td>
                <td className="border-b px-2.5 py-1.5">{p.source.replace(/\s*\[\w+\]\s*$/, "")}{p.category && <span className="ml-1.5 text-xs text-muted-foreground">{p.category}</span>}</td>
                <td className="border-b px-2.5 py-1.5 text-right font-mono text-bad">{p.played}</td>
                <td className="border-b px-2.5 py-1.5 text-right font-mono text-good">{p.best}</td>
                <td className="border-b px-2.5 py-1.5 text-right text-muted-foreground">{p.gap ?? "–"}</td>
              </tr>
            ))}
            {!P.length && <tr><td className="px-2.5 py-3 text-muted-foreground" colSpan={5}>no positions</td></tr>}
          </tbody>
        </table>
      </div>
      {cur && (
        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <Lbl>reference (depth {cur.depth}, side to move's view)</Lbl>
            <div className="space-y-0.5 text-[13px] tnum">
              {cur.ref.map((r) => (
                <div key={r.move} className="flex items-center justify-between gap-2 rounded px-2 py-0.5 hover:bg-muted">
                  <span className="font-mono font-semibold">{r.move}
                    {r.move === cur.best && <span className="ml-2 font-sans text-[11px] font-semibold text-good">best</span>}
                    {r.move === cur.played && <span className="ml-2 font-sans text-[11px] font-semibold text-bad">played in the game</span>}</span>
                  <span className={cn(r.score > 0 ? "text-good" : r.score < 0 ? "text-bad" : "")}>{fmtScore(r.score)}</span>
                </div>
              ))}
            </div>
          </div>
          <div>
            <Lbl>past suite runs on this position</Lbl>
            {!runs.length ? <p className="text-[13px] text-muted-foreground">no suite run on this file yet</p> : (
              <table className="w-full text-[12.5px] tnum">
                <tbody>
                  {runs.map((r) => { const per = r.per[cur.source.replace(/\s*\[\w+\]\s*$/, "")] || r.per[cur.source] || [];
                    return (
                      <tr key={r.name + r.when} className="border-b">
                        <td className="py-1 pr-2 font-semibold [overflow-wrap:anywhere]">{r.name}</td>
                        {per.map((x) => <td key={x.budget} className="py-1 pr-2 text-right"><span className="text-muted-foreground">{x.budget}</span> <span className="font-mono">{x.move}</span> <span className={x.loss > 0 ? "text-bad" : "text-good"}>{x.loss > 0 ? `-${x.loss}` : "✓"}</span></td>)}
                        {!per.length && <td className="py-1 text-muted-foreground">–</td>}
                      </tr>
                    ); })}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}
      <p className="mt-3 text-xs text-muted-foreground">Click a position to load it. On the board: green = reference best move, red dashed = the move played in the game. mid_tune / mid_holdout (default): >= 11 pieces, mined from SPRT games; cb_tune / cb_holdout: endgames from the CheckerBoard games; both checked by a deep reference search.</p>
    </div>
  );
}
