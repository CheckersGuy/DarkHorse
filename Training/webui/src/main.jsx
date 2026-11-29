import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { UIProvider } from "@/lib/store";
import App from "./App";
import "./index.css";

const qc = new QueryClient({ defaultOptions: { queries: { staleTime: 10000, refetchOnWindowFocus: true } } });
ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <QueryClientProvider client={qc}>
      <TooltipProvider>
        <UIProvider>
          <App />
          <Toaster position="bottom-center" richColors closeButton />
        </UIProvider>
      </TooltipProvider>
    </QueryClientProvider>
  </React.StrictMode>
);
