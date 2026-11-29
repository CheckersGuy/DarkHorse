import { cn } from "@/lib/utils";
export const Table = ({ className, ...p }) => (
  <div className="w-full overflow-x-auto rounded-lg border"><table className={cn("w-full border-separate border-spacing-0 text-[13.5px] tnum", className)} {...p} /></div>
);
export const Th = ({ className, ...p }) => (
  <th className={cn("whitespace-nowrap border-b bg-muted px-2.5 py-2 text-right text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground first:text-left", className)} {...p} />
);
export const Td = ({ className, ...p }) => <td className={cn("whitespace-nowrap border-b px-2.5 py-2 text-right align-top first:text-left [tr:last-child>&]:border-b-0", className)} {...p} />;
export const Tr = ({ className, ...p }) => <tr className={cn("transition-colors hover:bg-primary/[.04]", className)} {...p} />;
