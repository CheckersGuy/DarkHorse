import * as React from "react";
import { cn } from "@/lib/utils";
const base = "h-9 w-full min-w-0 rounded-md border bg-muted px-2.5 text-sm text-foreground transition-colors placeholder:text-muted-foreground/80 hover:border-muted-foreground/40 focus:border-primary focus:bg-card focus:outline-none focus:ring-[3.5px] focus:ring-primary/20";
export const Input = React.forwardRef(({ className, ...p }, ref) => <input ref={ref} className={cn(base, className)} {...p} />);
Input.displayName = "Input";
// native select, styled like the inputs (robust for forms, keyboard friendly)
export const NativeSelect = React.forwardRef(({ className, options = [], ...p }, ref) => (
  <select ref={ref} className={cn(base, "pr-8", className)} {...p}>
    {options.map((o) => (typeof o === "string" ? <option key={o} value={o}>{o}</option> : <option key={o.value} value={o.value}>{o.label}</option>))}
  </select>
));
NativeSelect.displayName = "NativeSelect";
