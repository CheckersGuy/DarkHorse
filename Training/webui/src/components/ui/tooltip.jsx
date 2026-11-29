import * as T from "@radix-ui/react-tooltip";
import { cn } from "@/lib/utils";
export const TooltipProvider = T.Provider;
// <Tip content="...">trigger</Tip>
export const Tip = ({ content, children, side = "top", className }) =>
  content ? (
    <T.Root delayDuration={100}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content side={side} sideOffset={6} className={cn("z-50 max-w-sm rounded-md bg-foreground px-2.5 py-1.5 text-xs font-semibold text-background shadow-lift animate-in fade-in-0 zoom-in-95", className)}>
          {content}
          <T.Arrow className="fill-foreground" />
        </T.Content>
      </T.Portal>
    </T.Root>
  ) : children;
