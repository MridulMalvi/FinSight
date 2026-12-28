import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import autoprefixer from "autoprefixer";
import tailwindcss from "tailwindcss";

export default defineConfig({
  root: "workspace",
  envDir: "..",
  plugins: [react()],
  css: {
    postcss: {
      plugins: [tailwindcss({ content: ["./workspace/index.html", "./workspace/src/**/*.{ts,tsx}"] }), autoprefixer()],
    },
  },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "../dist", emptyOutDir: true },
});
