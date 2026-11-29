import { useState } from "react";
import { useReactTable, getCoreRowModel, getSortedRowModel, flexRender } from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import { cn } from "@/lib/utils";

// generic sortable table: columns = TanStack column defs (meta.align "left", meta.wrap, meta.className)
export function DataTable({ data, columns, initialSort = [], rowClassName, limit, renderSub, getRowId }) {
  const [sorting, setSorting] = useState(initialSort);
  const table = useReactTable({ data, columns, state: { sorting }, onSortingChange: setSorting, getCoreRowModel: getCoreRowModel(), getSortedRowModel: getSortedRowModel(), getRowId });
  let rows = table.getRowModel().rows;
  if (limit) rows = rows.slice(0, limit);
  const align = (c) => (c.columnDef.meta?.align === "left" ? "text-left" : "text-right");
  return (
    <div className="w-full overflow-x-auto rounded-lg border">
      <table className="w-full border-separate border-spacing-0 text-[13.5px] tnum">
        <thead>
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id}>
              {hg.headers.map((h, i) => {
                const can = h.column.getCanSort(), s = h.column.getIsSorted();
                return (
                  <th key={h.id} onClick={can ? h.column.getToggleSortingHandler() : undefined} title={h.column.columnDef.meta?.tip}
                    className={cn("whitespace-nowrap border-b bg-muted px-2.5 py-2 text-[11.5px] font-semibold uppercase tracking-wider text-muted-foreground", i === 0 ? "text-left" : align(h.column), can && "cursor-pointer select-none hover:text-foreground", s && "text-foreground", h.column.columnDef.meta?.narrow === false && "hidden lg:table-cell")}>
                    <span className="inline-flex items-center gap-1">
                      {flexRender(h.column.columnDef.header, h.getContext())}
                      {can && (s === "asc" ? <ArrowUp className="h-3 w-3 text-primary" /> : s === "desc" ? <ArrowDown className="h-3 w-3 text-primary" /> : <ArrowUpDown className="h-3 w-3 opacity-40" />)}
                    </span>
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {rows.map((r) => [
            <tr key={r.id} className={cn("transition-colors hover:bg-primary/[.04]", rowClassName?.(r.original))}>
              {r.getVisibleCells().map((c, i) => (
                <td key={c.id} className={cn("border-b px-2.5 py-2 align-top", i === 0 ? "text-left" : align(c.column), c.column.columnDef.meta?.wrap ? "whitespace-normal" : "whitespace-nowrap", c.column.columnDef.meta?.className, c.column.columnDef.meta?.narrow === false && "hidden lg:table-cell")}>
                  {flexRender(c.column.columnDef.cell, c.getContext())}
                </td>
              ))}
            </tr>,
            renderSub?.(r.original),
          ])}
        </tbody>
      </table>
      {!rows.length && <div className="p-4 text-sm text-muted-foreground">nothing to show</div>}
    </div>
  );
}
