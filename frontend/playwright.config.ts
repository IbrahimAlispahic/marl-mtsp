import { defineConfig } from '@playwright/test'

// PW_MOCK=1 runs against mock/server.mjs instead of the real FastAPI backend.
const backend = process.env.PW_MOCK
  ? { command: 'node mock/server.mjs', url: 'http://localhost:8000/api/health' }
  : { command: 'cd ../backend && .venv/bin/uvicorn api.main:app --port 8000', url: 'http://localhost:8000/api/health', timeout: 120_000 }

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  use: { baseURL: 'http://localhost:5173', trace: 'retain-on-failure' },
  webServer: [
    { ...backend, reuseExistingServer: !process.env.CI },
    { command: 'npx vite --port 5173', url: 'http://localhost:5173', reuseExistingServer: !process.env.CI },
  ],
})
