import { ResponsiveContainer, ComposedChart, Line, Area, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from "recharts";

const tipStyle = { background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5, boxShadow: "var(--shadow-lift)" };
// data: [{x, y, lo?, hi?}]; refs: [{y, label}]; fmt(y) for the tooltip
export function LineChartBox({ data, height = 240, refs = [], xLabel = "", yFmt = (v) => v, tipLabel = (x) => `${xLabel} ${x}`, band, area = true, domain }) {
  if (!data || data.length < 1) return <div className="text-sm text-muted-foreground">no data yet</div>;
  const d = band ? data.map((p) => ({ ...p, range: [p.lo, p.hi] })) : data;
  // y range from the data (+5 % margin, reference lines included), so the filled area never clips the line
  const ys = data.flatMap((p) => (band ? [p.lo, p.hi] : [p.y])).concat(refs.map((r) => r.y)).filter((v) => v != null && isFinite(v));
  const lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.05 || 1;
  // nice axis: round the range to a step of 1, 2, 2.5 or 5 x 10^k (about 4 intervals)
  const raw = (hi - lo + 2 * pad) / 4, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw);
  const y0 = Math.floor((lo - pad) / step) * step, y1 = Math.ceil((hi + pad) / step) * step;
  const yDomain = [y0, y1];
  const yTicks = Array.from({ length: Math.round((y1 - y0) / step) + 1 }, (_, i) => +(y0 + i * step).toPrecision(12));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <ComposedChart data={d} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="fillA" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="rgb(var(--primary))" stopOpacity={0.22} />
              <stop offset="100%" stopColor="rgb(var(--primary))" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="x" type="number" allowDecimals={false} domain={["dataMin", "dataMax"]} tickFormatter={(v) => v.toLocaleString("en-US")} tickLine={false} />
          <YAxis width={56} tickFormatter={yFmt} domain={domain || yDomain} ticks={domain ? undefined : yTicks} tickLine={false} axisLine={false} />
          <Tooltip contentStyle={tipStyle} labelFormatter={tipLabel} formatter={(v, name) => (name === "range" ? [`${yFmt(v[0])} … ${yFmt(v[1])}`, "± error"] : [yFmt(v), name])} />
          {refs.map((r) => <ReferenceLine key={r.label} y={r.y} stroke="rgb(var(--muted-fg))" strokeDasharray="4 4" label={{ value: r.label, position: "insideTopRight", fontSize: 11, fill: "rgb(var(--muted-fg))" }} />)}
          {band && <Area dataKey="range" stroke="none" fill="rgb(var(--primary))" fillOpacity={0.15} isAnimationActive={false} />}
          {area && !band && <Area dataKey="y" stroke="none" fill="url(#fillA)" baseValue={yDomain[0]} isAnimationActive={false} tooltipType="none" />}
          {/* points visible while there are few (e.g. one epoch: a single point instead of nothing) */}
          <Line dataKey="y" stroke="rgb(var(--primary))" strokeWidth={2.25} dot={data.length <= 30 ? { r: 3, strokeWidth: 0, fill: "rgb(var(--primary))" } : false}
            activeDot={{ r: 4 }} isAnimationActive={false} name="value" />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
export function Sparkline({ points, refY, width = 120, height = 26 }) {
  if (!points || points.length < 2) return null;
  const ys = points.map((p) => p[1]).concat(refY ?? []);
  const lo = Math.min(...ys), hi = Math.max(...ys), x0 = points[0][0], x1 = points[points.length - 1][0] || 1;
  const X = (x) => 1 + ((width - 2) * (x - x0)) / (x1 - x0 || 1), Y = (y) => 2 + (height - 4) * (1 - (y - lo) / (hi - lo || 1));
  return (
    <svg width={width} height={height} className="block">
      {refY != null && <line x1="0" x2={width} y1={Y(refY)} y2={Y(refY)} stroke="rgb(var(--muted-fg))" strokeDasharray="2 3" opacity=".7" />}
      <path d={"M" + points.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("L")} fill="none" stroke="rgb(var(--primary))" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}
