import * as CheckboxPrimitive from "@radix-ui/react-checkbox";
import { Check } from "lucide-react";
import { cn } from "@/lib/utils";
export const Checkbox = ({ className, ...p }) => (
  <CheckboxPrimitive.Root className={cn("peer h-4 w-4 shrink-0 rounded-[5px] border border-muted-foreground/50 bg-card focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-primary/30 data-[state=checked]:border-primary data-[state=checked]:bg-primary data-[state=checked]:text-white", className)} {...p}>
    <CheckboxPrimitive.Indicator className="flex items-center justify-center"><Check className="h-3 w-3" strokeWidth={3.5} /></CheckboxPrimitive.Indicator>
  </CheckboxPrimitive.Root>
);
