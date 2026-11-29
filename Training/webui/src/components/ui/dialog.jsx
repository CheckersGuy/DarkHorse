import * as D from "@radix-ui/react-dialog";
import * as A from "@radix-ui/react-alert-dialog";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import { buttonVariants } from "./button";

const overlay = "fixed inset-0 z-50 bg-black/40 backdrop-blur-[2px] data-[state=open]:animate-in data-[state=open]:fade-in-0";
const content = "fixed left-1/2 top-1/2 z-50 w-[calc(100%-32px)] max-w-lg -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-card p-6 shadow-lift data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95";

export const Dialog = D.Root;
export const DialogContent = ({ className, children, title, ...p }) => (
  <D.Portal>
    <D.Overlay className={overlay} />
    <D.Content className={cn(content, className)} {...p}>
      {title && <D.Title className="mb-3 text-base font-bold">{title}</D.Title>}
      {children}
      <D.Close className="absolute right-4 top-4 rounded-sm text-muted-foreground hover:text-foreground"><X className="h-4 w-4" /></D.Close>
    </D.Content>
  </D.Portal>
);

// confirmation dialog: <Confirm open title text confirmLabel danger onConfirm onOpenChange/>
export const Confirm = ({ open, onOpenChange, title, text, confirmLabel = "OK", danger, onConfirm }) => (
  <A.Root open={open} onOpenChange={onOpenChange}>
    <A.Portal>
      <A.Overlay className={overlay} />
      <A.Content className={content}>
        <A.Title className="text-base font-bold">{title}</A.Title>
        {text && <A.Description asChild><div className="mt-2 text-sm text-muted-foreground">{text}</div></A.Description>}
        <div className="mt-5 flex justify-end gap-2">
          <A.Cancel className={buttonVariants({ variant: "outline" })}>Cancel</A.Cancel>
          <A.Action className={buttonVariants({ variant: danger ? "danger" : "default" })} onClick={onConfirm}>{confirmLabel}</A.Action>
        </div>
      </A.Content>
    </A.Portal>
  </A.Root>
);
