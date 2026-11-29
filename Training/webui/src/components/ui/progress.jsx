import { cn } from "@/lib/utils";
export const Bar = ({ value = 0, className, thin }) => (
  <div className={cn("w-full overflow-hidden rounded-full bg-muted-foreground/15", thin ? "h-1.5" : "h-2", className)}>
    <div className="grad h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
  </div>
);
