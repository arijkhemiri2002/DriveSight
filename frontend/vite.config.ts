import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";
import { defineConfig } from "vite";

// Dev: Vite serves the app on :5173 and forwards /api to the FastAPI server on :8000.
// Build: `npm run build` writes frontend/dist, which FastAPI serves on :8000.
const API = process.env.DRIVESIGHT_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": { target: API, changeOrigin: true } },
  },
  build: { outDir: "dist", sourcemap: false },
});
