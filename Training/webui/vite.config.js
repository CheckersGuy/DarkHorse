import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

// built into dist/ and served by Training/scripts/control_server.py (http://localhost:8765);
// `npm run dev` proxies the API to the running server
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } },
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 1200 },
});
