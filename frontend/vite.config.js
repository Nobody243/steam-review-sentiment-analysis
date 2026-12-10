import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the React app runs on port 5173 and forwards /api to the Python server.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { chunkSizeWarningLimit: 900 },
});
