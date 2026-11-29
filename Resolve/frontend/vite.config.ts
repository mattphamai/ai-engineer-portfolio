import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies API calls to the Resolve backend on :8000,
// so the browser app and the API behave like one origin while
// developing. A production build talks to VITE_API_BASE instead.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/ask": "http://localhost:8000",
      "/agent": "http://localhost:8000",
      "/health": "http://localhost:8000",
      "/ingest": "http://localhost:8000",
    },
  },
});
