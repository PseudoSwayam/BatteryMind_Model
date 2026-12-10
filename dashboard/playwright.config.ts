import { defineConfig } from '@playwright/test';
import path from 'node:path';

const edge = process.env.OJAS_EDGE_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const dashboardDir = process.cwd();
const rootDir = path.resolve(dashboardDir, '..');
const python = path.join(rootDir, '.venv', 'Scripts', 'python.exe');
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL: 'http://127.0.0.1:5173',
    browserName: 'chromium',
    launchOptions: { executablePath: edge },
    headless: true,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  webServer: [
    { command: 'npm.cmd run dev -- --host 127.0.0.1', cwd: dashboardDir, url: 'http://127.0.0.1:5173', reuseExistingServer: true, timeout: 60_000 },
    { command: `"${python}" -m uvicorn api.main:app --host 127.0.0.1 --port 8000`, cwd: rootDir, url: 'http://127.0.0.1:8000/api/health', reuseExistingServer: true, timeout: 120_000 },
  ],
});
