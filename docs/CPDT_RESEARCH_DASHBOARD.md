# CPDT research evaluation API and dashboard

## API

The FastAPI service exposes a read-only evaluation endpoint:

- `GET /api/research/evaluation` returns the saved trajectory, survival, calibration, OOD and stage-ablation tables plus the audited canonical-cohort summary.
- `GET /api/research/evaluation/{category}` returns one table (`trajectory`, `survival`, `calibration`, `ood`, or `stages`).

Only allow-listed result files are read. Missing files return `status: unavailable` and `evaluation_status: artifact_missing`; invalid categories return HTTP 404. CSV NaNs are serialized as JSON null. Responses include logical source labels, cohort, and evaluation status without exposing machine-specific filesystem paths.

The React Results page calls the endpoint using `VITE_API_BASE_URL` (default `http://127.0.0.1:8000/api`). Its CPDT research panel has five tabs and charts for matched point-RUL MAE, Uno C-index, held-out interval coverage, OOD flag/synthetic shift rates, and stage-feature MAE. Tables remain available beneath each plot. When the API is unavailable, the UI shows an explicit error; it does not fall back to invented values.

## Run locally

```powershell
# Terminal 1, repository root
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2, dashboard directory
cd dashboard
npm run dev -- --host 127.0.0.1
```

To point a deployed frontend at a separately hosted API, set `VITE_API_BASE_URL` at build time and configure the backend's `BATTERYMIND_CORS_ORIGINS` for that frontend origin. These evaluation routes provide read-only offline research artifacts; they do not train models on request.

## Limits

The charted results have different estimands and partitions. Event-only point metrics are not survival metrics, calibration rows use a dedicated 74/25/25 cell split, and OOD rows are from a separate 86/19/19 cell split. The UI displays cohort/source status, but these tables should not be combined into one model leaderboard. No browser automation framework is configured; frontend verification in this run consisted of TypeScript checking, production build, and live HTTP/API smoke checks.
