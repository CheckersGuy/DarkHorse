import { cn } from "@/lib/utils";
export const Card = ({ className, ...p }) => <div className={cn("dh-card rounded-xl border bg-card p-5 shadow-card", className)} {...p} />;
export const CardTitle = ({ className, children, right, ...p }) => (
  <div className="mb-3.5 flex flex-wrap items-center justify-between gap-3">
    <h2 className={cn("text-base font-bold tracking-tight", className)} {...p}>{children}</h2>
    {right}
  </div>
);
export const Stat = ({ label, value, sub, children, className }) => (
  <Card className={cn("transition-shadow hover:shadow-lift", className)}>
    <div className="lbl text-[13px] text-muted-foreground">{label}</div>
    <div className="tnum mt-0.5 text-[28px] font-bold leading-tight tracking-tight">{value}</div>
    {children}
    {sub != null && <div className="mt-1 text-[13px] text-muted-foreground">{sub}</div>}
  </Card>
);
