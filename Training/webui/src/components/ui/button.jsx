import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva } from "class-variance-authority";
import { cn } from "@/lib/utils";

export const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-md font-semibold transition-all focus-visible:outline-none focus-visible:ring-[3.5px] focus-visible:ring-primary/30 disabled:pointer-events-none disabled:opacity-50 [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default: "dh-btn grad-135 text-primary-foreground shadow-[0_4px_12px_rgb(var(--primary)/.28)] hover:brightness-110 hover:-translate-y-px active:translate-y-0",
        outline: "border bg-muted text-foreground hover:border-primary hover:bg-primary/10",
        ghost: "text-muted-foreground hover:bg-muted hover:text-foreground",
        danger: "border border-bad/40 bg-bad/10 text-bad hover:bg-bad/15",
        link: "text-primary underline-offset-2 hover:underline px-0",
      },
      size: { default: "h-9 px-4 text-sm", sm: "h-7 px-2.5 text-xs rounded-[7px]", lg: "h-11 px-5 text-[14.5px]", icon: "h-8 w-8" },
    },
    defaultVariants: { variant: "default", size: "default" },
  }
);

export const Button = React.forwardRef(({ className, variant, size, asChild = false, type = "button", ...props }, ref) => {
  const Comp = asChild ? Slot : "button";
  return <Comp ref={ref} type={asChild ? undefined : type} className={cn(buttonVariants({ variant, size }), className)} {...props} />;
});
Button.displayName = "Button";
