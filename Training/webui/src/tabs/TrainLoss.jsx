import { ResponsiveContainer, ComposedChart, Line, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { Card, CardTitle } from "@/components/ui/card";

const tipStyle = { background: "rgb(var(--card))", border: "1px solid rgb(var(--border))", borderRadius: 10, fontSize: 12.5, boxShadow: "var(--shadow-lift)" };

// Training loss of the running training (mean of the logged steps between two progress lines of
// the trainer, about every 20 s; run_status.py job.train_loss = [[epoch + fraction, loss], ...])
// with the validation loss of every finished epoch (job.epochs[i][4], drawn at the epoch's end).
export default function TrainLoss({ j }) {
  const tl = j.train_loss || [];
  const val = (j.epochs || []).map((e) => ({ x: e[0] + 1, v: e[4] }));
  if (!tl.length && !val.length) {
    return (
      <Card>
        <CardTitle>Training loss</CardTitle>
        <div className="text-sm text-muted-foreground">
          no values yet: the trainer writes one about every 2,000 batches (runs started before this feature show none)
        </div>
      </Card>
    );
  }
  const train = tl.map((p) => ({ x: p[0], t: p[1] }));
  const ys = train.map((p) => p.t).concat(val.map((p) => p.v));
  // y range from the recent half of the curve: the first minutes of a run are far higher and
  // would flatten everything after them
  const recent = train.slice(Math.floor(train.length / 2)).map((p) => p.t).concat(val.map((p) => p.v));
  const lo = Math.min(...(recent.length ? recent : ys)), hi = Math.max(...(recent.length ? recent : ys));
  const pad = (hi - lo) * 0.15 || Math.abs(hi) * 0.05 || 1;
  const small = Math.abs(hi) < 0.1;
  const fmt = (v) => (v == null ? "–" : v.toFixed(small ? 5 : 4));
  const last = tl[tl.length - 1];
  const xMax = Math.max(j.max_epochs || 1, ...train.map((p) => p.x), ...val.map((p) => p.x));
  return (
    <Card>
      <CardTitle>
        Training loss{" "}
        <span className="font-normal text-muted-foreground">
          (updated about every 20 s{last ? `; latest ${fmt(last[1])} at epoch ${last[0].toFixed(2)}` : ""})
        </span>
      </CardTitle>
      <div className="h-[300px]">
        <ResponsiveContainer>
          <ComposedChart margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="x" type="number" domain={[0, xMax]} allowDecimals={false} tickLine={false}
              label={{ value: "epoch", position: "insideBottomRight", offset: -2, fontSize: 11, fill: "rgb(var(--muted-fg))" }} />
            <YAxis width={68} domain={[lo - pad, hi + pad]} allowDataOverflow tickFormatter={fmt} tickLine={false} axisLine={false} />
            <Tooltip contentStyle={tipStyle} labelFormatter={(x) => `epoch ${(+x).toFixed(2)}`} formatter={(v, name) => [fmt(v), name]} />
            <Legend wrapperStyle={{ fontSize: 12.5 }} />
            <Line data={train} dataKey="t" name="training loss" stroke="rgb(var(--primary))" strokeWidth={2} dot={false} isAnimationActive={false} />
            {val.length > 0 && (
              <Scatter data={val} dataKey="v" name="validation loss (end of epoch)" fill="rgb(var(--fg))" isAnimationActive={false} />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-1 text-xs text-muted-foreground">
        Training loss = mean over the batches since the previous point (QAT, the same loss as the validation).
        The validation loss is computed once per epoch on the whole validation set.
      </p>
    </Card>
  );
}
