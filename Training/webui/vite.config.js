import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

// built into dist/ and served by Training/scripts/control_server.py (http://localhost:8765);
// `npm run dev` proxies the API to the running server
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } },
  build: {
    outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 600,
    // libraries in their own files: they change rarely, so the browser keeps them cached
    // (immutable asset URLs) when only the page's own code is rebuilt
    rollupOptions: { output: { manualChunks(id) {
      if (!id.includes("node_modules")) return;
      if (/recharts|d3-|victory|decimal\.js|lodash/.test(id)) return "charts";
      if (/react-markdown|remark|micromark|mdast|unified|hast|vfile|unist|property-information|character-|decode-named|space-separated|comma-separated|trim-lines|bail|ccount|zwitch|longest-streak|markdown-table|escape-string|devlop|html-url|is-plain-obj|trough|estree|style-to|inline-style/.test(id)) return "markdown";
      if (/@radix-ui|@floating-ui|sonner|cmdk|aria-hidden|react-remove-scroll|use-sidecar|use-callback-ref|get-nonce|react-style-singleton|detect-node-es|tslib/.test(id)) return "ui";
      if (/@fontsource/.test(id)) return;
      return "vendor";
    } } },
  },
});
