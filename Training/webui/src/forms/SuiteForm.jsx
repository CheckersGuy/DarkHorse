import { useState } from "react";
import { post } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { FormGrid, Field, TextF, SelF , buildOptions } from "./FormKit";

export default function SuiteForm({ c, onDone }) {
  const [v, set] = useState({ name: "", suite: "cb_losses.suite", binary: "MainEngine-avx512", budgets: "25000,75000,150000", options: "" });
  const submit = async (e) => { e.preventDefault(); if ((await post("/api/queue/suite", v)).ok) onDone(); };
  return (
    <form onSubmit={submit}>
      <FormGrid>
        <Field label="label"><TextF v={v} set={set} k="name" required pattern="[A-Za-z0-9_]{1,40}" placeholder="e.g. se16_forcing" /></Field>
        <Field label="suite"><SelF v={v} set={set} k="suite" options={c.suites || []} /></Field>
        <Field label="engine build"><SelF v={v} set={set} k="binary" options={buildOptions(c)} /></Field>
        <Field label="node budgets"><TextF v={v} set={set} k="budgets" /></Field>
        <Field label="engine options" wide><TextF v={v} set={set} k="options" placeholder="empty = embedded nets and defaults, e.g. SE_MARGIN_X16=16" /></Field>
      </FormGrid>
      <p className="mt-3 text-xs text-muted-foreground">Deterministic (node budgets, 1 thread); runs in the tools lane of the queue.</p>
      <div className="mt-4 flex justify-end"><Button type="submit">Add to queue</Button></div>
    </form>
  );
}
