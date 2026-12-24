import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// 개발 중에는 /api 요청을 로컬 FastAPI(8000)로 넘긴다. 배포 때는 빌드 결과를 FastAPI가 같이 서빙한다.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
