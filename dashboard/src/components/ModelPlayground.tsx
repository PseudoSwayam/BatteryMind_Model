import { useEffect, useMemo, useState } from 'react';
import {
  Activity, AlertTriangle, BatteryCharging, ChevronDown, CircleHelp,
  Database, FlaskConical, LoaderCircle, Play, RotateCcw, ShieldCheck,
} from 'lucide-react';
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';

type MetricMap = Record<string, number>;
type Model = {
  id: string; name: string; task: string; dataset: string; dataset_id: string; input_type: string;
  features: string[]; metrics: MetricMap; target_definition: string;
  split_strategy: string; observation_window_cycles?: number; landmark?: number; supported_landmarks?: number[];
};
type Dataset = { id: string; name: string; cells: number; observed_eol: number; right_censored: number };
type CellSummary = {
  cell_id: string; batch_id: string; cycle_count: number; event_observed: boolean;
  soh_at_100: number | null; soh_at_400: number | null;
};
type CellDetail = { cell_id: string; event_observed: boolean; cycle_options: number[] };
type PredictResult = {
  model_id: string; model: string; task: string; prediction: number | null; unit: string; prediction_label?: string; actual: number | null;
  absolute_error: number | null; cell_id: string | null; cycle_index: number | null;
  features_used?: string[]; feature_count?: number; source: string; metrics: MetricMap;
  evaluation_warning?: string; interpretation?: string; anomaly_cycles?: number;
  cycles_scored?: number; anomaly_threshold?: number;
  trajectory?: Array<{ cycle_index: number; observed_capacity_ah: number | null; predicted_capacity_median_ah: number | null; capacity_p10_ah: number | null; capacity_p90_ah: number | null }>;
  rul_p10_cycles?: number | null; rul_p90_cycles?: number | null; trajectory_status?: string; rul_status?: string;
  survival_crossing_probability_model_implied?: number; forecast_horizon_cycles?: number;
  decision?: string; decision_reasons?: string[]; ood_status?: string; ood_score?: number | null;
  ood_threshold?: number | null; ood_method?: string; uncertainty_method?: string;
  sensor_quality_source_cycle?: number;
  sensor_evidence_status?: string; sensor_quality?: { sensor_quality_score: number; reliability_class: string } | null;
};
type Evaluation = {
  points: Array<{ cycle_index: number | null; actual: number | null; predicted: number | null; absolute_error?: number | null; fold?: number | null }>;
  metrics: MetricMap; evaluation_basis: string;
};
type SensorResult = {
  sensor_quality: { sensor_quality_score: number; reliability_class: string; sensor_scores: Record<string, Record<string, number>> };
  baseline_sensor_quality: { sensor_quality_score: number; reliability_class: string; sensor_scores: Record<string, Record<string, number>> };
  baseline_detected_anomalies: string[]; newly_detected_anomalies: string[]; baseline_decision: string;
  detected_anomalies: string[]; severity: string; decision: string; prediction_allowed: boolean;
  uncertainty_note: string; points_original: Array<Record<string, number | null>>;
  points_modified: Array<Record<string, number | null>>; fault_type: string; source: string;
};

const API = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api').replace(/\/$/, '');
const taskLabel: Record<string, string> = {
  soh: 'State of Health (SoH)', rul: 'Remaining Useful Life (RUL)', early_life: 'Total cycle life from an early window',
  survival_risk: 'Relative survival risk', anomaly: 'Curve reconstruction anomaly score',
};
const faultOptions = [
  ['none', 'No injected fault'], ['missing_readings', 'Missing readings'],
  ['abnormal_voltage', 'Abnormal voltage'], ['temperature_spike', 'Temperature spike +15°C'],
  ['current_anomaly', 'Current anomaly'], ['sudden_fluctuation', 'Sudden fluctuation'],
  ['out_of_range', 'Out-of-range values'], ['stuck_reading', 'Stuck sensor reading'],
];
const fmt = (v: number | null | undefined, digits = 2) => v == null || !Number.isFinite(v) ? '—' : v.toFixed(digits);

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
  });
  if (!response.ok) {
    let message = `API request failed (${response.status})`;
    try {
      const body = await response.json();
      message = typeof body.detail === 'string' ? body.detail : body.detail?.message || message;
    } catch { /* Preserve the HTTP status message. */ }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

const CURATED_MODEL_IDS = new Set([
  // Developed models
  'matr_cpdt_rul',
  'matr_deepsurv_risk',
  'matr_cnn_lstm_autoencoder',
  'matr_aft_rul_100',
  'matr_rul_hybrid_catboost_100',
  'matr_rul_hybrid_ridge_100',
  // Top-performing baseline models
  'matr_soh_catboost',
  'matr_soh_extratrees',
  'matr_rul_extratrees',
  'matr_rul_catboost',
  'matr_early_100_extratrees',
  'matr_early_100_catboost',
  'nasa_soh_catboost',
  'nasa_soh_extratrees',
  'nasa_rul_extratrees',
  'nasa_rul_catboost',
  'nasa_rul_ridge',
]);

export default function ModelPlayground() {
  const [models, setModels] = useState<Model[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState('matr_published124');
  const [cells, setCells] = useState<CellSummary[]>([]);
  const [modelId, setModelId] = useState('matr_soh_catboost');
  const [cellId, setCellId] = useState('');
  const [cycleIndex, setCycleIndex] = useState(100);
  const [cellDetail, setCellDetail] = useState<CellDetail | null>(null);
  const [features, setFeatures] = useState<Record<string, number | null>>({});
  const [featuresEdited, setFeaturesEdited] = useState(false);
  const [featureError, setFeatureError] = useState('');
  const [health, setHealth] = useState<{ status: string; models_loaded: number; dataset_loaded: boolean; device: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [result, setResult] = useState<PredictResult | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [history, setHistory] = useState<PredictResult[]>([]);
  const [fault, setFault] = useState('temperature_spike');
  const [sensorBusy, setSensorBusy] = useState(false);
  const [sensorError, setSensorError] = useState('');
  const [sensorResult, setSensorResult] = useState<SensorResult | null>(null);
  const [sensorChannel, setSensorChannel] = useState<'voltage_v' | 'current_a' | 'temperature_c'>('temperature_c');

  const datasetModels = models.filter((item) => item.dataset_id === datasetId && CURATED_MODEL_IDS.has(item.id));
  const model = datasetModels.find((item) => item.id === modelId);
  const groupedModels = useMemo(() => {
    const groups = new Map<string, Model[]>();
    for (const item of datasetModels) {
      const list = groups.get(item.task) || [];
      list.push(item); groups.set(item.task, list);
    }
    return [...groups.entries()];
  }, [datasetModels]);
  const sortableCycles = cellDetail?.cycle_options || [];
  const manualFeatureNames = model?.features || [];

  useEffect(() => {
    let live = true;
    Promise.all([api<Model[]>('/models'), api<Dataset[]>('/datasets'), api<typeof health>('/health')])
      .then(([available, availableDatasets, status]) => {
      if (!live) return;
      setModels(available); setDatasets(availableDatasets); setHealth(status);
      const preferred = available.find((m) => m.id === modelId && m.dataset_id === datasetId) ||
        available.find((m) => m.dataset_id === datasetId);
      if (preferred) setModelId(preferred.id);
    }).catch((error: Error) => live && setLoadError(error.message));
    return () => { live = false; };
  }, []);

  useEffect(() => {
    let live = true;
    api<CellSummary[]>(`/datasets/${datasetId}/cells`).then((cellRows) => {
      if (!live) return;
      setCells(cellRows);
      const healthy = [...cellRows].filter((c) => c.soh_at_100 != null)
        .sort((a, b) => (b.soh_at_100 || 0) - (a.soh_at_100 || 0))[0];
      setCellId(healthy?.cell_id || cellRows[0]?.cell_id || '');
    }).catch((error: Error) => live && setLoadError(error.message));
    return () => { live = false; };
  }, [datasetId]);

  useEffect(() => {
    const preferred = datasetModels.find((item) => item.id === modelId) || datasetModels[0];
    if (preferred && preferred.id !== modelId) setModelId(preferred.id);
  }, [datasetId, models]);

  useEffect(() => {
    if (!cellId || !model) return;
    let live = true;
    setResult(null); setEvaluation(null); setSensorResult(null);
    api<CellDetail>(`/datasets/${datasetId}/cells/${encodeURIComponent(cellId)}`)
      .then((detail) => {
        if (!live) return;
        setLoadError('');
        setFeatureError('');
        setCellDetail(detail);
        const options = detail.cycle_options;
        const defaultCycle = model.task === 'rul' && model.landmark ? model.landmark :
          datasetId === 'nasa' && model.task === 'rul' && options.includes(20) ? 20 :
          options.includes(100) ? 100 : options[Math.min(options.length - 1, 0)];
        if (defaultCycle) setCycleIndex(defaultCycle);
      }).catch((error: Error) => live && setLoadError(error.message));
    return () => { live = false; };
  }, [datasetId, cellId, modelId]);

  useEffect(() => {
    if (!model || !cellId || model.input_type === 'sequence' || model.input_type === 'cpdt_trajectory') { setFeatures({}); return; }
    let live = true;
    const params = new URLSearchParams({ model_id: model.id, cell_id: cellId, dataset_id: datasetId });
    if (model.task === 'early_life') params.set('observation_window_cycles', String(model.observation_window_cycles));
    else params.set('cycle_index', String(model.landmark || cycleIndex));
    api<Record<string, unknown>>(`/sample?${params.toString()}`).then((sample) => {
      if (!live) return;
      const vector = sample.features as Record<string, number | null>;
      setFeatures(vector || {}); setFeaturesEdited(false); setFeatureError('');
    }).catch((error: Error) => { if (live) { setFeatures({}); setFeatureError(error.message); } });
    return () => { live = false; };
  }, [datasetId, modelId, cellId, cycleIndex]);

  const choosePreset = (kind: 'healthy' | 'degrading' | 'critical' | 'sample' | 'fault') => {
    if (!cells.length) return;
    let selected: CellSummary | undefined;
    if (kind === 'healthy') selected = [...cells].filter((c) => c.soh_at_100 != null).sort((a, b) => (b.soh_at_100 || 0) - (a.soh_at_100 || 0))[0];
    else if (kind === 'degrading') selected = [...cells].filter((c) => c.soh_at_100 != null).sort((a, b) => (a.soh_at_100 || 0) - (b.soh_at_100 || 0))[Math.floor(cells.length / 2)];
    else if (kind === 'critical') {
      const at400 = [...cells].filter((c) => c.soh_at_400 != null).sort((a, b) => (a.soh_at_400 || 0) - (b.soh_at_400 || 0));
      selected = at400[0] || [...cells].filter((c) => c.soh_at_100 != null).sort((a, b) => (a.soh_at_100 || 0) - (b.soh_at_100 || 0))[0];
    }
    else selected = cells[0];
    if (!selected) selected = cells[0];
    setCellId(selected.cell_id);
    const desired = kind === 'critical' ? (datasetId === 'nasa' ? 80 : 400) : 100;
    if (selected.cycle_count >= desired) setCycleIndex(desired);
    else setCycleIndex(selected.cycle_count);
    if (kind === 'fault') {
      setFault('temperature_spike');
      window.setTimeout(() => document.getElementById('sensortrust-demo')?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 0);
    }
    setLoadError('');
  };

  const runPrediction = async () => {
    if (!model || !cellId) return;
    setLoading(true); setLoadError(''); setResult(null); setEvaluation(null);
    try {
      const body: Record<string, unknown> = { model_id: model.id, dataset_id: datasetId, cell_id: cellId };
      if (model.input_type !== 'sequence' && model.input_type !== 'cpdt_trajectory') {
        if (featureError) throw new Error(featureError);
        if (Object.keys(features).length !== model.features.length) throw new Error('Load a dataset observation before prediction.');
        if (featuresEdited) body.features = features;
        body.cycle_index = model.landmark || cycleIndex;
        if (model.task === 'early_life') body.observation_window_cycles = model.observation_window_cycles;
      } else body.cycle_index = cycleIndex;
      const prediction = await api<PredictResult>('/predict', { method: 'POST', body: JSON.stringify(body) });
      setResult(prediction); setHistory((previous) => [prediction, ...previous].slice(0, 8));
      if (prediction.task !== 'anomaly') {
        try {
          const scored = await api<Evaluation>('/evaluate', { method: 'POST', body: JSON.stringify({ model_id: model.id, dataset_id: datasetId, cell_id: cellId, cycle_index: model.landmark || cycleIndex }) });
          setEvaluation(scored);
        } catch { /* A live prediction remains useful if its OOF sample record is absent. */ }
      }
    } catch (error) { setLoadError(error instanceof Error ? error.message : 'Prediction failed.'); }
    finally { setLoading(false); }
  };

  const runSensorTest = async () => {
    if (!cellId || datasetId !== 'matr_published124') return;
    setSensorBusy(true); setSensorError(''); setSensorResult(null);
    try {
      const response = await api<SensorResult>('/sensor-test', { method: 'POST', body: JSON.stringify({ cell_id: cellId, cycle_index: cycleIndex, fault_type: fault }) });
      setSensorResult(response);
    } catch (error) { setSensorError(error instanceof Error ? error.message : 'Sensor test failed.'); }
    finally { setSensorBusy(false); }
  };

  const sensorPoints = sensorResult ? sensorResult.points_original.map((point, index) => ({
    sample: point.sample, original: point[sensorChannel], modified: sensorResult.points_modified[index]?.[sensorChannel],
  })) : [];
  const evaluationPoints = evaluation?.points || [];

  return <section className="page-section playground-section" id="playground">
    <div className="playground-head">
      <div><span className="eyebrow">Live model testing</span><h2>Model Playground</h2>
        <p>Run saved OJAS models on measured MATR cell data, inspect held-out comparisons, and stress-test sensor evidence.</p>
      </div>
      <div className={`api-status ${health?.status === 'ok' ? 'online' : ''}`}><i />
        {health?.status === 'ok' ? `API ready · ${health.models_loaded} models` : 'API not connected'}
      </div>
    </div>

    {loadError && !models.length && <div className="playground-api-error"><AlertTriangle size={17} /><div><strong>FastAPI backend is unavailable</strong><span>{loadError} Start it with <code>.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000</code>.</span></div></div>}

    <div className="playground-grid">
      <div className="playground-controls panel">
        <div className="panel-heading"><div><span className="eyebrow">01 · Choose a model</span><h3>What do you want to estimate?</h3></div><FlaskConical size={19} /></div>
        <label className="field-label">Trained model<select value={modelId} onChange={(event) => { setModelId(event.target.value); setLoadError(''); setFeatureError(''); setSensorError(''); setResult(null); setEvaluation(null); setSensorResult(null); }} disabled={!models.length}>
          {groupedModels.map(([task, options]) => <optgroup key={task} label={taskLabel[task] || task}>{options.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</optgroup>)}
        </select></label>
        {model && <div className="model-contract"><div className="contract-title"><span>{taskLabel[model.task]}</span><span className="contract-dot" /></div>
          <p>{model.target_definition}</p>
          <div className="contract-meta"><span><b>Dataset</b>{model.dataset}</span><span><b>Inputs</b>{model.input_type === 'sequence' ? 'Measured sequence tensor · 100 × 256 × 4' : model.input_type === 'cpdt_trajectory' ? 'Measured history through the selected landmark' : `${model.features.length} exact trained features`}</span><span><b>Evaluation</b>{model.split_strategy}</span></div>
          {Object.keys(model.metrics || {}).length > 0 && <div className="stored-metrics">{Object.entries(model.metrics).filter(([key]) => ['mae','rmse','r2','c_index'].includes(key) || /_(cycle_100)$/.test(key)).map(([key, value]) => <span key={key}><b>{key.replace('mae_cycle_', 'MAE @ ').replace('rmse_cycle_', 'RMSE @ ').replace('c_index_cycle_', 'C-index @ ').replaceAll('_', ' ')}</b>{fmt(value, 3)}</span>)}</div>}
        </div>}

        <div className="sample-picker">
          <div className="sample-picker-title"><span className="eyebrow">02 · Select measured data</span><span className="actual-tag"><Database size={12} /> Actual records</span></div>
          <label className="field-label">Dataset<select value={datasetId} onChange={(event) => { setDatasetId(event.target.value); setResult(null); setEvaluation(null); setFeatureError(''); setLoadError(''); setSensorError(''); setSensorResult(null); }}>
            {datasets.filter((item) => models.some((entry) => entry.dataset_id === item.id)).map((item) => <option key={item.id} value={item.id}>{item.name} · {item.cells} cells</option>)}
          </select></label>
          <div className="preset-row">
            <button onClick={() => choosePreset('healthy')}>Healthy</button><button onClick={() => choosePreset('degrading')}>Degrading</button>
            <button onClick={() => choosePreset('critical')}>Critical</button><button onClick={() => choosePreset('sample')}>Sample</button>{datasetId === 'matr_published124' && <button onClick={() => choosePreset('fault')}>Sensor fault</button>}
          </div>
          <label className="field-label">Battery cell<select value={cellId} onChange={(event) => { setCellId(event.target.value); setResult(null); setEvaluation(null); setFeatureError(''); setLoadError(''); setSensorError(''); setSensorResult(null); }}>
            {cells.map((item) => <option key={item.cell_id} value={item.cell_id}>{item.cell_id} · {item.batch_id} · {item.event_observed ? 'EOL observed' : 'right-censored'}</option>)}
          </select></label>
          {model?.task === 'early_life' && <div className="window-note"><Activity size={14} /> This trained model uses exactly its first {model.observation_window_cycles} valid measured cycles.</div>}
          {model?.input_type === 'cpdt_trajectory' && <div className="window-note"><Activity size={14} /> CPDT-RUL truncates history at this landmark, uses the MATR 0.88 Ah EOL threshold, and estimates RUL from the future capacity crossing.</div>}
          {model?.input_type !== 'sequence' && model?.task !== 'early_life' && <label className="field-label">Measured cycle / prediction landmark<select value={cycleIndex} onChange={(event) => setCycleIndex(Number(event.target.value))}>{(model?.input_type === 'cpdt_trajectory' ? (model.supported_landmarks || []).filter((cycle) => sortableCycles.includes(cycle)) : sortableCycles).map((cycle) => <option key={cycle} value={cycle}>Cycle {cycle}</option>)}</select></label>}
          <span className="source-caption">Presets choose actual observed records based on measured SoH at the stated cycle. They are not synthetic battery traces. NASA RUL labels are withheld for its right-censored cell.</span>
        </div>

        {model?.input_type !== 'sequence' && model?.input_type !== 'cpdt_trajectory' && <details className="feature-editor"><summary><span>Review / edit exact model inputs</span><ChevronDown size={15} /></summary>
          {featureError ? <p className="inline-error">{featureError}</p> : <><p>These are the same engineered fields and order used by the saved training pipeline. No extra feature names are accepted.</p>
            <div className="feature-fields">{manualFeatureNames.map((name) => <label key={name} title={name}>{name}<input type="number" step="any" value={features[name] ?? ''} onChange={(event) => { setFeaturesEdited(true); setFeatures((current) => ({ ...current, [name]: event.target.value === '' ? null : Number(event.target.value) })); }} /></label>)}</div>
          </>}
        </details>}
        {model?.input_type === 'sequence' && <div className="sequence-note"><Activity size={15} /><span>Sequence inputs come from the audited 4-channel curve tensor. The selected cell is routed through the saved CNN-LSTM checkpoint.</span></div>}
        <button className="playground-run" onClick={runPrediction} disabled={loading || !model || !cellId || (!!featureError && model?.input_type !== 'sequence')}>
          {loading ? <LoaderCircle className="spin" size={16} /> : <Play size={16} fill="currentColor" />} {loading ? 'Running real inference…' : 'Run prediction'}
        </button>
        {loadError && models.length > 0 && <p className="inline-error">{loadError}</p>}
      </div>

      <div className="playground-output">
        <div className="panel prediction-panel">
          <div className="panel-heading"><div><span className="eyebrow">03 · Model response</span><h3>{result ? result.model : 'Your prediction will appear here'}</h3></div><BatteryCharging size={20} /></div>
          {result ? <>
            <div className="prediction-main"><div><span>{result.prediction_label || (result.interpretation ? result.model : 'Model output')}</span><strong>{fmt(result.prediction, result.task === 'survival_risk' ? 3 : 2)}<small> {result.unit}</small></strong></div>
              {result.actual != null && <div className="actual-output"><span>Measured reference</span><strong>{fmt(result.actual, 2)}<small> {result.unit}</small></strong></div>}
              {result.absolute_error != null && <div className="error-output"><span>Absolute error</span><strong>{fmt(result.absolute_error, 2)}<small> {result.unit}</small></strong></div>}
            </div>
            {result.interpretation && <p className="prediction-interpretation">{result.interpretation}{result.anomaly_cycles != null ? ` Flagged ${result.anomaly_cycles} of ${result.cycles_scored} scored cycles; stored threshold ${fmt(result.anomaly_threshold, 3)}.` : ''}</p>}
            {result.trajectory && <>
              <div className="stored-metrics"><span><b>MC dropout P10–P90</b>{result.rul_p10_cycles == null ? 'No reliable crossing' : `${fmt(result.rul_p10_cycles, 0)}–${fmt(result.rul_p90_cycles, 0)} cycles`}</span><span><b>Evidence decision</b>{result.decision || '—'}</span><span><b>Input shift</b>{result.ood_status || '—'}{result.ood_score != null && result.ood_threshold != null ? ` · score ${fmt(result.ood_score, 1)} / limit ${fmt(result.ood_threshold, 1)}` : ''}</span></div>
              {result.decision_reasons?.length ? <ul className="decision-reasons">{result.decision_reasons.map((reason, index) => <li key={`${index}-${reason}`}>{reason}</li>)}</ul> : null}
              <div className="playground-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={result.trajectory} margin={{ top: 8, right: 14, left: 0, bottom: 8 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="cycle_index" tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis domain={['dataMin - 0.03', 'dataMax + 0.03']} tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip /><Legend /><Line dataKey="observed_capacity_ah" name="Observed capacity" stroke="#92704d" strokeWidth={2} dot={false} connectNulls /><Line dataKey="predicted_capacity_median_ah" name="Predicted latent capacity" stroke="#b28a56" strokeWidth={2} dot={false} connectNulls /><Line dataKey="capacity_p10_ah" name="Dropout P10 (uncalibrated)" stroke="#c7b399" strokeDasharray="4 4" dot={false} connectNulls /><Line dataKey="capacity_p90_ah" name="Dropout P90 (uncalibrated)" stroke="#c7b399" strokeDasharray="4 4" dot={false} connectNulls /></LineChart></ResponsiveContainer></div>
              <p className="chart-footnote">Dashed lines show an uncalibrated Monte Carlo dropout spread, not a validated prediction interval. EOL threshold: 0.88 Ah. SensorTrust: {result.sensor_quality ? `quality ${fmt(result.sensor_quality.sensor_quality_score, 0)}/100 from cycle ${result.sensor_quality_source_cycle}` : 'no matched intra-cycle sensor archive after cycle 100; decision requires verification'}.</p>
            </>}
            {result.rul_p10_cycles != null && !result.trajectory && <div className="stored-metrics">
              <span><b>AFT P10–P90 (uncalibrated)</b>{fmt(result.rul_p10_cycles, 0)}–{fmt(result.rul_p90_cycles, 0)} cycles</span>
              <span><b>Prediction status</b>{result.rul_status || '—'}</span>
              <span><b>Evidence decision</b>{result.decision || '—'}</span>
              <span><b>Model-implied crossing by {result.forecast_horizon_cycles ?? '—'} cycles</b>{result.survival_crossing_probability_model_implied == null ? '—' : `${fmt(result.survival_crossing_probability_model_implied * 100, 1)}%`}</span>
            </div>}
            {result.evaluation_warning && <p className="evaluation-warning"><CircleHelp size={14} />{result.evaluation_warning}</p>}
            {result.features_used && <p className="feature-used">Used {result.feature_count} feature fields from {result.source}.</p>}
          </> : <div className="prediction-empty"><div><Activity size={23} /></div><p>Select a model and real cell observation, then run the saved artifact.</p></div>}
        </div>

        <div className="panel oof-panel"><div className="panel-heading"><div><span className="eyebrow">Held-out comparison</span><h3>{evaluation?.points.length ? 'Recorded out-of-fold predictions' : 'Cell-wise validation trace'}</h3></div><ShieldCheck size={18} /></div>
          {evaluation && evaluationPoints.length && model?.task === 'survival_risk' ? <>
            <div className="survival-note"><strong>Relative risk, not remaining cycles</strong><p>DeepSurv estimates relative hazard. The event indicator and observed follow-up time below describe the held-out cohort; they are not cycle-life predictions for this cell.</p></div>
            <div className="oof-metric-row">{Object.entries(evaluation.metrics).map(([key, value]) => <span key={key}><b>{key.toUpperCase()}</b>{fmt(value, 3)}</span>)}</div>
            <p className="chart-footnote">{evaluation.evaluation_basis}</p>
          </> : evaluation && evaluationPoints.length ? <>
            <div className="playground-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={evaluationPoints} margin={{ top: 10, right: 14, left: 0, bottom: 8 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="cycle_index" tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} label={{ value: model?.task === 'early_life' ? 'Early-life window (cycles)' : model?.task === 'survival_risk' ? 'Observed time (cycles)' : 'Cycle index', position: 'insideBottom', offset: -2, fill: '#9b8a76', fontSize: 10 }} /><YAxis tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip /><Legend /><Line dataKey="actual" name="Actual" stroke="#92704d" strokeWidth={2} dot={false} connectNulls /><Line dataKey="predicted" name="OOF predicted" stroke="#b28a56" strokeWidth={2} dot={{ r: 2 }} connectNulls /></LineChart></ResponsiveContainer></div>
            <div className="oof-metric-row">{Object.entries(evaluation.metrics).map(([key, value]) => <span key={key}><b>{key.toUpperCase()}</b>{fmt(value, 3)}</span>)}</div>
            <p className="chart-footnote">{evaluation.evaluation_basis}</p>
          </> : <div className="oof-empty">Run a prediction to load the saved held-out trace for this same cell and model. Reported model metrics are cell-grouped OOF.</div>}
        </div>
      </div>
    </div>

    {datasetId === 'matr_published124' ? <div className="panel sensor-panel" id="sensortrust-demo"><div className="panel-heading"><div><span className="eyebrow">04 · SensorTrust</span><h3>Would you trust this sensor window?</h3><p>Faults are injected into a copy of an actual measured cycle; the original stays unchanged.</p></div><ShieldCheck size={20} /></div>
      <div className="sensor-controls"><label className="field-label">Controlled fault<select value={fault} onChange={(event) => setFault(event.target.value)}>{faultOptions.map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
        <label className="field-label">Signal to inspect<select value={sensorChannel} onChange={(event) => setSensorChannel(event.target.value as typeof sensorChannel)}><option value="temperature_c">Temperature · °C</option><option value="voltage_v">Voltage · V</option><option value="current_a">Current · A</option></select></label>
        <button className="sensor-run" onClick={runSensorTest} disabled={sensorBusy || !cellId}>{sensorBusy ? <LoaderCircle className="spin" size={15} /> : <FlaskConical size={15} />} Run sensor check</button>
      </div>
      {sensorError && <p className="inline-error">{sensorError}</p>}
      {sensorResult && <div className="sensor-result">
        <div className="sensor-kpis"><div><span>Sensor quality after fault</span><strong>{fmt(sensorResult.sensor_quality.sensor_quality_score, 1)}<small> / 100</small></strong><small>Original: {fmt(sensorResult.baseline_sensor_quality.sensor_quality_score, 1)} / 100</small></div><div><span>Severity</span><strong className={`severity-${sensorResult.severity}`}>{sensorResult.severity}</strong></div><div><span>Decision</span><strong className={`decision-${sensorResult.decision.toLowerCase().replaceAll(' ', '-')}`}>{sensorResult.decision}</strong><small>Original: {sensorResult.baseline_decision}</small></div></div>
        <div className="sensor-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={sensorPoints} margin={{ top: 8, right: 12, left: 0, bottom: 3 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="sample" tick={{ fill: '#9b8a76', fontSize: 9 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: '#9b8a76', fontSize: 9 }} axisLine={false} tickLine={false} /><Tooltip /><Legend /><Line dataKey="original" name="Original measured" stroke="#92704d" strokeWidth={1.8} dot={false} connectNulls /><Line dataKey="modified" name="After controlled fault" stroke="#b28a56" strokeWidth={1.8} dot={false} connectNulls /></LineChart></ResponsiveContainer></div>
        <div className="sensor-findings"><strong><AlertTriangle size={14} /> Detection evidence</strong><span>Present in the original trace</span><ul>{sensorResult.baseline_detected_anomalies.map((item) => <li key={`base-${item}`}>{item}</li>)}</ul><span>Newly increased after the controlled fault</span><ul>{sensorResult.newly_detected_anomalies.map((item) => <li key={`new-${item}`}>{item}</li>)}</ul><span>All threshold findings after fault: {sensorResult.detected_anomalies.join('; ')}. {sensorResult.source}. {sensorResult.uncertainty_note}</span></div>
      </div>}
      {!sensorResult && <div className="sensor-placeholder"><span>1</span> Select a measured cell and cycle <i /> <span>2</span> Choose a fault <i /> <span>3</span> Run SensorTrust against original and modified signals</div>}
    </div> : <div className="panel sensor-panel"><div className="panel-heading"><div><span className="eyebrow">04 · SensorTrust</span><h3>Measured sensor curves not available for NASA demo</h3><p>NASA’s processed cycle feature table supports model inference; the aligned curve tensor required by SensorTrust is MATR-only in this project.</p></div><ShieldCheck size={20} /></div></div>}

    {history.length > 0 && <div className="panel history-panel"><div className="panel-heading"><div><span className="eyebrow">This session</span><h3>Recent inference runs</h3></div><button className="history-clear" onClick={() => setHistory([])}><RotateCcw size={13} /> Clear</button></div><div className="history-list">{history.map((item, index) => <div key={`${item.model_id}-${item.cell_id}-${index}`}><span>{item.model}</span><b>{fmt(item.prediction, 2)} {item.unit}</b><small>{item.cell_id}</small></div>)}</div></div>}
    <p className="playground-disclaimer">Research demonstration. MATR metrics come from grouped out-of-fold evaluation; a live prediction uses the saved final fit. DeepSurv is relative risk, and SensorTrust quality values are heuristic rather than calibrated confidence.</p>
  </section>;
}

