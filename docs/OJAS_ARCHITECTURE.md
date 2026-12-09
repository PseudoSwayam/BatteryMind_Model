# OJAS platform architecture

OJAS keeps the existing React/Vite application and FastAPI service. The browser loads dataset definitions, cells, samples, model metadata, saved offline evaluation tables, and live predictions through `/api/*`. Model weights and dataset files remain server-side.

## Research data flow

```mermaid
flowchart LR
  Raw[Existing raw datasets] --> Prep[Validated cycle tables]
  Prep --> Feat[Training-fold features]
  Feat --> Base[Tabular SoH / RUL baselines]
  Feat --> CPDT[CPDT trajectory model]
  Feat --> Surv[AFT and DeepSurv]
  CPDT --> Cross[Dataset EOL threshold crossing]
  Base --> Reg[Versioned OOF benchmark registry]
  Surv --> IPCW[IPCW metrics cross-checked with scikit-survival]
  Cross --> API[FastAPI inference and research routes]
  Reg --> API
  IPCW --> API
  API --> UI[OJAS research showcase and playground]
```

The canonical MATR cohort is kept separate from raw MATR extraction, NASA, and Mendeley. Point-RUL metrics include only observed EOL cells. Censored cells contribute to survival objectives and survival evaluation, not fabricated point labels. DeepSurv is relative-risk only. CPDT live uncertainty remains model-implied and uncalibrated, so the evidence gate returns VERIFY when a calibrated interval is required.

The browser uses static evidence metadata for supplementary datasets and a live FastAPI dataset manifest for the currently loaded MATR/NASA records. The research-results panel reads the versioned benchmark registry and other allow-listed result files; absent artifacts are represented as unavailable.
