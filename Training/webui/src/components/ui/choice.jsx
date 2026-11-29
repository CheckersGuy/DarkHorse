import { cn } from "@/lib/utils";

// one-of-n choice as clickable tiles
// options: strings or {value, label, hint}
export function Choice({ value, onChange, options = [], className, size = "md", mono }) {
  const opts = options.map((o) => (typeof o === "object" ? o : { value: o, label: o }));
  return (
    <div className={cn("flex flex-wrap gap-1.5", className)}>
      {opts.map((o) => {
        const on = String(o.value) === String(value ?? "");
        return (
          <button key={String(o.value)} type="button" onClick={() => onChange(String(o.value))} title={o.title}
            className={cn("dh-tile rounded-lg border text-left transition-colors focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-primary/30",
              size === "sm" ? "px-2.5 py-1 text-[12.5px]" : "px-3 py-1.5 text-[13.5px]", mono && "font-mono text-[12.5px]",
              on ? "dh-tile-on border-primary bg-primary/10 font-semibold text-foreground shadow-[inset_0_0_0_1px_rgb(var(--primary))]"
                 : "bg-muted text-muted-foreground hover:border-primary/60 hover:text-foreground")}>
            {o.label}
            {o.hint && <span className="block text-[11px] font-normal text-muted-foreground">{o.hint}</span>}
          </button>
        );
      })}
    </div>
  );
}
