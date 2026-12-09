# OJAS local deployment and current hosting boundary

## Local development

Run from the repository root in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
cd dashboard
npm install
npm run dev
```

For a frontend build:

```powershell
cd dashboard
npm run build
```

Install the Python test runner and execute the backend/unit suite with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Configure API access with `VITE_API_BASE_URL` at frontend build time and `OJAS_CORS_ORIGINS` for the backend. `OJAS_HOST` and `OJAS_PORT` configure direct module startup. No machine-specific absolute workspace paths are sent to the browser.

## Hosting boundary

The React/Vite frontend can be hosted on Vercel as static assets, but the current Python service, local model checkpoints, and local research datasets do not run inside that static deployment. The backend and artifacts must be hosted on a Python-capable service with persistent/read-only artifact access, then `VITE_API_BASE_URL` and CORS origins must point to it. This repository does not yet include a production cloud artifact store, authentication, or a managed backend deployment configuration. Do not deploy the research POC as a field-validated BMS.

## Browser verification

Install Playwright with `npm install`, set `OJAS_EDGE_PATH` if Edge is installed elsewhere, then run `npm run test:e2e`. The test config uses the locally installed Edge executable and starts/reuses the local frontend/API. Screenshots/traces are written under ignored `dashboard/test-results/`.
