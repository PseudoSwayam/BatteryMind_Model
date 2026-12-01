# BatteryMind Project Explorer

An offline React dashboard for exploring the BatteryMind repository, its datasets, model architectures, training evidence, and evaluation scores. The browser uses `src/data/projectData.json`, a compact snapshot generated from repository CSV/JSON artifacts. It does not load raw battery files or model weights and does not perform live inference.

## Run locally

Requirements: Node.js 20.19+ (or 22.12+) and npm.

```powershell
cd dashboard
npm install
npm run dev
```

Open the local URL printed by Vite. Create a static production build with `npm run build`, and inspect it locally with `npm run preview`.

## Refresh the evidence snapshot

From the repository root, after the Python metrics/report artifacts exist:

```powershell
.\.venv\Scripts\python.exe dashboard\scripts\build_snapshot.py
```

This writes `src/data/projectData.json`. It includes summarized dataset metadata, measured model metrics, selected OOF example rows, recorded training series, SHAP values, anomaly results, and cross-domain results. Raw data, private environment paths, model checkpoints, and prediction-serving dependencies are not required by the UI.

## Evidence and architecture notes

See `project-knowledge.md` for model/task status and source traceability. The CNN-LSTM/DeepSurv diagram reconstructs executable layer definitions. Tree model diagrams represent algorithm flow because fitted tree topology is not published as a layer graph. Illustrative workflow diagrams are labeled separately from model inference. Missing values or unavailable artifacts are presented as unavailable rather than estimated.

For a plain-language page-by-page walkthrough, see [`presentation-script.md`](presentation-script.md).

The interface can be hosted as static files. No `.env` file or backend is required.

The landing hero uses a full-screen Three.js particle field: three continuously flowing, interwoven charge-signal ribbons on the light product background, with a quiet center for the headline. It is an illustration, not a measured battery trace. The scene pauses when it is offscreen, respects reduced-motion settings, and has a static light gradient fallback if WebGL is unavailable.
