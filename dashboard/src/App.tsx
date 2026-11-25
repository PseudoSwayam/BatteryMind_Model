import { useMemo, useState } from 'react';
import {
  Activity, ArrowDownRight, ArrowUpRight, BatteryCharging, BookOpen,
  BrainCircuit, ChevronDown, ChevronRight, CircleHelp, Cpu, Database,
  ExternalLink, FileSearch, Gauge, GitBranch, Layers3, Menu,
  Network, Search, ShieldCheck, Sparkles, Table2, X,
} from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import snapshotJson from './data/projectData.json';
import { modelCatalog } from './data/models';
import { ArchitectureDiagram } from './components/ArchitectureDiagram';
import type { MetricRow, ModelSpec, ProjectSnapshot } from './types/project';

const data = snapshotJson as unknown as ProjectSnapshot;
const nav = [
  { id: 'overview', label: 'Overview', icon: Gauge },
  { id: 'workflow', label: 'System workflow', icon: GitBranch },
  { id: 'datasets', label: 'Dataset explorer', icon: Database },
  { id: 'models', label: 'Model architecture', icon: Layers3 },
  { id: 'metrics', label: 'Targets & metrics', icon: Table2 },
  { id: 'evaluation', label: 'Results & comparison', icon: Activity },
  { id: 'evidence', label: 'Evidence & limits', icon: ShieldCheck },
];

const num = (value: unknown, fallback = 0) => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};
const fmt = (value: unknown, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '—';
const COLORS = ['#b5e47d', '#74c7b1', '#76aef0', '#e8b86f', '#cf99ec', '#ed8b79', '#a7b4c2'];

function App() {
  const [active, setActive] = useState('overview');
  const [mobileNav, setMobileNav] = useState(false);
  const navigate = (id: string) => {
    setActive(id);
    setMobileNav(false);
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? 'open' : ''}`}>
      <div className="brand"><div className="brand-mark"><BatteryCharging size={21} /></div><div><strong>BatteryMind</strong><span>RESEARCH EXPLORER</span></div><button className="mobile-close" onClick={() => setMobileNav(false)} aria-label="Close navigation"><X size={18} /></button></div>
      <div className="side-label">PROJECT</div>
      <div className="project-switch"><div className="project-orb">BM</div><div><strong>Battery prognostics</strong><span>Research proof of concept</span></div><ChevronDown size={15} /></div>
      <div className="side-label nav-label">EXPLORER</div>
      <nav aria-label="Dashboard sections">
        {nav.map(({ id, label, icon: Icon }) => <button className={`nav-link ${active === id ? 'selected' : ''}`} key={id} onClick={() => navigate(id)}>
          <Icon size={17} strokeWidth={1.8} /><span>{label}</span>{active === id && <span className="nav-indicator" />}
        </button>)}
      </nav>
      <div className="sidebar-spacer" />
      <div className="gpu-status"><span className="status-dot" /><div><strong>RTX 5060</strong><span>CUDA · device 0</span></div><span className="gpu-chip">GPU</span></div>
      <div className="sidebar-foot"><span>Build snapshot · 25 Nov 2026</span><span className="foot-version">v1.0</span></div>
    </aside>

    {mobileNav && <button className="scrim" aria-label="Close menu" onClick={() => setMobileNav(false)} />}
    <main className="main-area">
      <header className="topbar">
        <button className="mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={20} /></button>
        <div className="breadcrumb"><span>BatteryMind</span><ChevronRight size={14} /><strong>{nav.find((item) => item.id === active)?.label ?? 'Overview'}</strong></div>
        <div className="topbar-actions"><span className="offline-pill"><span /> Offline evaluation</span><button className="icon-button" title="About this evidence snapshot" onClick={() => navigate('evidence')}><CircleHelp size={17} /></button></div>
      </header>
      <div className="content-wrap">
        <OverviewSection navigate={navigate} />
        <WorkflowSection />
        <DatasetSection />
        <ModelSection />
        <MetricsSection />
        <EvaluationSection />
        <EvidenceSection />
        <footer className="page-footer"><div className="brand-mark small"><BatteryCharging size={15} /></div><span>BatteryMind · research explorer</span><span className="footer-divider" /> <span>Evidence snapshot generated from repository artifacts</span><button onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>Back to top ↑</button></footer>
      </div>
    </main>
  </div>;
}

function SectionHeading({ eyebrow, title, body, number }: { eyebrow: string; title: string; body?: string; number: string }) {
  return <div className="section-heading"><div className="section-number">{number}</div><div><span className="eyebrow">{eyebrow}</span><h2>{title}</h2>{body && <p>{body}</p>}</div></div>;
}

function OverviewSection({ navigate }: { navigate: (id: string) => void }) {
  const r100 = data.hybridScores.find((row) => row.task === 'rul_point' && num(row.landmark_cycle) === 100 && row.model.includes('Ridge'));
  const base100 = data.matrRulScores.find((row) => row.status === 'evaluated' && row.model === 'CatBoost' && num(row.cutoff_requested_cycles) === 100);
  return <section className="page-section overview-section" id="overview">
    <div className="hero-grid">
      <div className="hero-copy">
        <div className="hero-kicker"><span className="kicker-dot" /> BATTERY HEALTH · LIFETIME · TRUST</div>
        <h1>Explore the models<br /><span>behind the battery.</span></h1>
        <p>{data.project.description} Follow the evidence from source data to held-out predictions, inspect model internals, and compare experiments without mixing their targets.</p>
        <div className="hero-actions"><button className="primary-button" onClick={() => navigate('models')}><Layers3 size={16} /> Explore architectures <ArrowDownRight size={15} /></button><button className="quiet-button" onClick={() => navigate('evaluation')}>View experiment results <ChevronRight size={15} /></button></div>
        <div className="hero-meta"><span><span className="status-dot" /> Cell-wise validation</span><span><Cpu size={14} /> NVIDIA RTX 5060</span><span><FileSearch size={14} /> Source-traceable</span></div>
      </div>
      <div className="hero-visual">
        <div className="visual-top"><span className="eyebrow">Research map</span><span className="live-tag">REPOSITORY SNAPSHOT</span></div>
        <div className="orbital-wrap"><div className="orbital orbital-a" /><div className="orbital orbital-b" /><div className="orbital orbital-c" /><div className="orbit-core"><BatteryCharging size={34} /><span>Battery<br />signals</span></div><div className="orbit-node node-data"><Database size={16} /><small>DATA</small></div><div className="orbit-node node-model"><BrainCircuit size={17} /><small>MODELS</small></div><div className="orbit-node node-eval"><Activity size={17} /><small>EVAL</small></div><div className="orbit-node node-trust"><ShieldCheck size={17} /><small>TRUST</small></div></div>
        <div className="visual-caption"><span>FROM MEASUREMENTS</span><i /> <span>TO EVIDENCE-GATED OUTPUTS</span></div>
      </div>
    </div>
    <div className="stat-grid">{data.project.stats.map((item, index) => <div className="stat-card" key={item.label}><div className="stat-icon">{index === 0 ? <Database size={17} /> : index === 1 ? <BatteryCharging size={17} /> : index === 2 ? <Table2 size={17} /> : <Sparkles size={17} />}</div><span className="stat-value">{item.value}</span><strong>{item.label}</strong><small>{item.detail}</small></div>)}</div>
    <div className="overview-lower">
      <div className="panel result-highlight"><div className="panel-heading"><div><span className="eyebrow">Strongest point-RUL result</span><h3>A targeted gain at cycle 100</h3></div><span className="gain-badge"><ArrowDownRight size={14} /> 12.2% lower MAE</span></div><p>Physics/protocol Ridge compared with the stored CatBoost baseline on the same 43 held-out EOL cells.</p><div className="compare-bars"><div className="compare-row"><span>Baseline · CatBoost</span><div className="bar-track"><i style={{ width: '74%' }} /></div><b>{fmt(base100?.mae)} <small>cycles</small></b></div><div className="compare-row"><span>Hybrid · Ridge</span><div className="bar-track highlight"><i style={{ width: '65%' }} /></div><b>{fmt(r100?.mae)} <small>cycles</small></b></div></div><button className="text-link" onClick={() => navigate('evaluation')}>Inspect the paired evaluation <ChevronRight size={14} /></button></div>
      <div className="panel cohort-panel"><div className="panel-heading"><div><span className="eyebrow">Cohort at a glance</span><h3>124 canonical MATR cells</h3></div><span className="outline-chip">Severson 2019</span></div><div className="cohort-visual"><div className="cohort-number"><strong>43</strong><span>observed EOL</span></div><div className="cohort-bar"><i /></div><div className="cohort-number muted"><strong>81</strong><span>right-censored</span></div></div><div className="cohort-note"><span className="warning-marker">!</span><span>Every observed EOL event is from the June 2017 batch. Cell-wise CV does not test held-out-batch transfer.</span></div><button className="text-link" onClick={() => navigate('datasets')}>Open dataset details <ChevronRight size={14} /></button></div>
    </div>
    <div className="section-endnote"><span>01 / 06</span><span>Begin with the system path, then inspect data, architectures, and evaluation evidence.</span></div>
  </section>;
}

const workflow = [
  { title: 'Ingest', short: 'MAT / CSV', icon: Database, detail: 'NASA MATLAB records, MATR v7.3/HDF5 batches, Mendeley CSV, and exploratory MATR diagnostics remain separate at ingestion.' },
  { title: 'Validate', short: 'Schema + cohort', icon: ShieldCheck, detail: 'Field-level parsing, record validity, canonical MATR selection, censoring labels, and raw-data integrity checks.' },
  { title: 'Transform', short: 'Cycles + signals', icon: Activity, detail: 'Cycle summaries, early-window statistics, Q(V) descriptors, curve interpolation, masks, and training-fold scaling.' },
  { title: 'Train', short: 'Baselines + hybrids', icon: BrainCircuit, detail: 'Cell-grouped regressors, self-supervised CNN-LSTM reconstruction, DeepSurv Cox risk, and censor-aware AFT.' },
  { title: 'Evaluate', short: 'OOF by cell', icon: Gauge, detail: 'MAE/RMSE/R² for continuous predictions; C-index for survival risk; synthetic-label anomaly metrics.' },
  { title: 'Gate', short: 'Evidence output', icon: Network, detail: 'SensorTrust and configurable decision rules combine quality, anomaly, shift, and uncertainty evidence where available.' },
];

function WorkflowSection() {
  const [step, setStep] = useState(0);
  const SelectedIcon = workflow[step].icon;
  return <section className="page-section" id="workflow">
    <SectionHeading number="02" eyebrow="System architecture" title="One path through the research stack" body="Trace the repository’s current workflow. Select a stage to inspect its inputs, operation, and outputs." />
    <div className="panel workflow-panel">
      <div className="workflow-rail">{workflow.map((item, index) => { const Icon = item.icon; return <button key={item.title} className={`workflow-step ${step === index ? 'active' : ''}`} onClick={() => setStep(index)}><span className="workflow-icon"><Icon size={17} /></span><span className="workflow-step-text"><strong>{item.title}</strong><small>{item.short}</small></span>{index < workflow.length - 1 && <span className="workflow-arrow">→</span>}</button>; })}</div>
      <div className="workflow-detail"><div className="workflow-detail-icon"><SelectedIcon size={20} /></div><div><span className="eyebrow">Stage {String(step + 1).padStart(2, '0')} · {workflow[step].title}</span><p>{workflow[step].detail}</p></div><div className="workflow-io"><span>INPUT</span><strong>{step === 0 ? 'Raw batch files' : workflow[step - 1]?.short ?? 'Repository files'}</strong><ArrowDownRight size={14} /><span>OUTPUT</span><strong>{workflow[step].short}</strong></div></div>
    </div>
    <div className="two-col-note"><div className="micro-note"><span className="micro-icon"><GitBranch size={16} /></span><div><strong>Validation stays grouped</strong><p>Battery records remain in one partition through grouped CV; fold-dependent transforms are fitted on training cells.</p></div></div><div className="micro-note"><span className="micro-icon warm"><ShieldCheck size={16} /></span><div><strong>Different targets stay separate</strong><p>NASA and MATR use distinct label definitions. Cross-domain scores are reported as domain-shift evidence, not a pooled leaderboard.</p></div></div></div>
    <div className="section-endnote"><span>02 / 06</span><span>Source traceability: <code>scripts/run_phase2.py</code> · <code>src/phase2_pipeline.py</code> · <code>scripts/run_final_validation.py</code></span></div>
  </section>;
}

function DatasetSection() {
  const [selectedId, setSelectedId] = useState(data.datasets[0].id);
  const [query, setQuery] = useState('');
  const selected = data.datasets.find((item) => item.id === selectedId) ?? data.datasets[0];
  const chartData = data.datasets.filter((d) => d.processedRows).map((d) => ({ name: d.name.split(' · ')[0], records: num(d.processedRows), cells: num(d.canonicalCells) }));
  const filtered = selected.schema.filter((row) => row.join(' ').toLowerCase().includes(query.toLowerCase()));
  return <section className="page-section" id="datasets">
    <SectionHeading number="03" eyebrow="Dataset explorer" title="Four sources, deliberately kept apart" body="The main validated experiments use MATR Severson and selected NASA cells. Other sources provide supplementary or exploratory evidence only." />
    <div className="dataset-tabs">{data.datasets.map((item) => <button key={item.id} className={item.id === selectedId ? 'active' : ''} onClick={() => { setSelectedId(item.id); setQuery(''); }}><span>{item.name}</span><small>{item.family}</small></button>)}</div>
    <div className="dataset-layout">
      <div className="panel dataset-summary">
        <div className="dataset-title-row"><div><span className="eyebrow">{selected.family}</span><h3>{selected.name}</h3></div><span className={`state-pill ${selected.status.includes('Trained') ? 'green' : ''}`}>{selected.status}</span></div>
        <p className="dataset-origin">{selected.origin}</p>
        <div className="dataset-stats">{[
          ['Raw cells / packs', selected.rawCells], ['Canonical cells', selected.canonicalCells], ['Cycle records', selected.processedRows], ['Feature columns', selected.features],
        ].map(([label, value]) => <div key={String(label)}><span>{label}</span><strong>{value === null ? 'Not documented' : Number(value).toLocaleString()}</strong></div>)}</div>
        {selected.id === 'matr-severson' && <div className="event-censor"><div><span>Observed EOL events</span><strong>43</strong></div><div className="event-track"><i /></div><div><span>Right-censored cells</span><strong>81</strong></div></div>}
        <div className="dataset-note"><span className="note-mark">i</span><p>{selected.note}</p></div>
        <div className="source-line"><FileSearch size={14} /> Evidence <code>{selected.source}</code></div>
      </div>
      <div className="panel records-panel"><div className="panel-heading"><div><span className="eyebrow">Processed cohort scale</span><h3>Records in modeling tables</h3></div><span className="muted-label">Actual repository counts</span></div><div className="chart-area records-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 12, right: 8, left: -18, bottom: 3 }}><CartesianGrid stroke="#26313b" vertical={false} /><XAxis dataKey="name" tick={{ fill: '#8796a5', fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: '#8796a5', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(v) => v >= 1000 ? `${Math.round(v / 1000)}k` : String(v)} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="records" name="processed cycle rows" radius={[5, 5, 0, 0]}>{chartData.map((_, index) => <Cell key={index} fill={COLORS[index % COLORS.length]} />)}</Bar></BarChart></ResponsiveContainer></div><div className="chart-footnote">MATR diagnostic data has no unified processed row count. Mendeley is one pack sequence, not 3,000 independent batteries.</div></div>
    </div>
    <div className="panel schema-panel"><div className="panel-heading"><div><span className="eyebrow">Feature and target schema</span><h3>What each field means in the experiment</h3></div><label className="search-box"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search fields" aria-label="Search dataset fields" /></label></div><div className="table-scroll"><table><thead><tr><th>Field / signal</th><th>Type / unit</th><th>Documented meaning</th><th>Role</th></tr></thead><tbody>{filtered.map((row, index) => <tr key={`${row[0]}-${index}`}><td><code>{row[0]}</code></td><td>{row[1]}</td><td>{row[2]}</td><td><span className="role-tag">{row[3]}</span></td></tr>)}</tbody></table>{filtered.length === 0 && <div className="empty-state">No documented fields match “{query}”.</div>}</div></div>
    <div className="section-endnote"><span>03 / 06</span><span>Feature summaries are examples of the verified model schema; not every feature appears in every dataset or model.</span></div>
  </section>;
}

function ChartTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  return <div className="chart-tooltip"><strong>{label}</strong>{payload.map((item: any) => <div key={item.dataKey}><i style={{ background: item.color ?? item.fill }} />{item.name}: <b>{fmt(item.value, 3)}</b></div>)}</div>;
}

function ModelSection() {
  const [category, setCategory] = useState<'All' | 'Baseline' | 'Developed' | 'System'>('All');
  const [selectedId, setSelectedId] = useState('cnn-lstm-deepsurv');
  const available = modelCatalog.filter((model) => category === 'All' || model.category === category);
  const selected = modelCatalog.find((model) => model.id === selectedId) ?? modelCatalog[0];
  const selectCategory = (value: typeof category) => { setCategory(value); const first = modelCatalog.find((item) => value === 'All' || item.category === value); if (first) setSelectedId(first.id); };
  return <section className="page-section" id="models">
    <SectionHeading number="04" eyebrow="Model architecture lab" title="Inspect the computation, not just the name" body="Choose an implemented model to inspect its input, actual component sequence, outputs, evidence status, and known limitations." />
    <div className="model-lab-layout">
      <aside className="model-picker panel"><div className="eyebrow">Model library</div><div className="filter-pills">{(['All', 'Baseline', 'Developed', 'System'] as const).map((item) => <button key={item} className={category === item ? 'active' : ''} onClick={() => selectCategory(item)}>{item}</button>)}</div><div className="model-list">{available.map((model) => <button className={`model-choice ${selected.id === model.id ? 'active' : ''}`} key={model.id} onClick={() => setSelectedId(model.id)}><span className={`model-category-dot ${model.category.toLowerCase()}`} /><span className="model-choice-main"><strong>{model.name}</strong><small>{model.status}</small></span><ChevronRight size={15} /></button>)}</div><div className="model-picker-note"><BookOpen size={14} /><span>Architecture facts are traced to source code and recorded configuration. Baseline tree topology is illustrative.</span></div></aside>
      <div className="model-detail-column">
        <div className="panel model-overview"><div className="model-title-row"><div><span className="eyebrow">{selected.category} model · {selected.status}</span><h3>{selected.name}</h3></div><span className={`model-badge ${selected.category.toLowerCase()}`}>{selected.category}</span></div><p>{selected.objective}</p><div className="io-columns"><div><span className="io-title"><ArrowDownRight size={14} /> INPUT</span><ul>{selected.inputs.map((item) => <li key={item}>{item}</li>)}</ul></div><div><span className="io-title output"><ArrowUpRight size={14} /> OUTPUT</span><ul>{selected.outputs.map((item) => <li key={item}>{item}</li>)}</ul></div></div><div className="training-strip"><Cpu size={15} /><div><strong>Training / configuration</strong><span>{selected.training}</span></div></div></div>
        <div className="panel architecture-panel"><ArchitectureDiagram spec={selected.architecture} title={selected.name} /><div className="model-facts"><div><span className="eyebrow">Limitations</span><p>{selected.limitation}</p></div><div><span className="eyebrow">Evidence files</span><div className="source-chips">{selected.source.map((source) => <code key={source}>{source}</code>)}</div></div></div></div>
        {selected.id === 'cnn-lstm-deepsurv' && selected.example && <SurvivalPredictionExample example={selected.example} />}
        {selected.id === 'physics-soh' && selected.example && <SohPredictionExample example={selected.example} />}
        {selected.id === 'physics-aft' && selected.example && <AftPredictionExample example={selected.example} />}
        {selected.example && ['physics-ridge','physics-catboost'].includes(selected.id) && <PredictionExample model={selected} />}
      </div>
    </div>
    <div className="section-endnote"><span>04 / 06</span><span>For trained models, diagrams follow executable code. Baseline tree diagrams show algorithm flow, not fitted tree structure.</span></div>
  </section>;
}

function PredictionExample({ model }: { model: ModelSpec }) {
  const example = model.example ?? {};
  return <div className="panel example-panel"><div className="panel-heading"><div><span className="eyebrow">Held-out example · OOF</span><h3>One recorded prediction</h3></div><span className="outline-chip">Not a live inference</span></div><p>This is an actual held-out cell prediction from a saved out-of-fold file. It illustrates output format; one sample is not a performance summary.</p><div className="example-grid"><div><span>Cell</span><strong>{example.cell_id ?? 'Not available'}</strong></div><div><span>Observation point</span><strong>{example.landmark_cycle ?? '—'} cycles</strong></div><div><span>Observed remaining life</span><strong>{fmt(example.actual_remaining_cycles, 0)} cycles</strong></div><div className="example-pred"><span>OOF estimate</span><strong>{fmt(example.oof_predicted_remaining_cycles, 0)} cycles</strong></div></div><small className="example-foot">Fold {example.fold ?? '—'} · Source: <code>results/predictions/matr_hybrid_physics_point_heads_oof.csv</code></small></div>;
}

function SurvivalPredictionExample({ example }: { example: MetricRow }) {
  return <div className="panel example-panel"><div className="panel-heading"><div><span className="eyebrow">Held-out survival example · OOF</span><h3>Relative-risk output</h3></div><span className="outline-chip">Not a probability</span></div><p>The model emits a risk score used to order survival risk. It does not directly predict a calibrated failure probability or cycle RUL.</p><div className="example-grid three"><div><span>Cell</span><strong>{example.cell_id}</strong></div><div><span>Observed time</span><strong>{fmt(example.time, 0)} cycles</strong></div><div className="example-pred"><span>Relative risk score</span><strong>{fmt(example.risk_score, 3)}</strong></div></div><small className="example-foot">Fold {example.fold} · Event observed: {Number(example.event) === 1 ? 'yes' : 'no (right-censored)'} · Source: <code>results/metrics/self_supervised_deepsurv/oof_survival_predictions.csv</code></small></div>;
}

function SohPredictionExample({ example }: { example: MetricRow }) {
  return <div className="panel example-panel"><div className="panel-heading"><div><span className="eyebrow">Held-out SoH example · OOF</span><h3>One cycle-level estimate</h3></div><span className="outline-chip">Offline evaluation</span></div><div className="example-grid three"><div><span>Cell · cycle</span><strong>{example.cell_id} · {example.cycle_index}</strong></div><div><span>Observed SoH</span><strong>{fmt(example.actual_soh_percent, 2)}%</strong></div><div className="example-pred"><span>OOF estimate</span><strong>{fmt(example.oof_predicted_soh_percent, 2)}%</strong></div></div><small className="example-foot">Fold {example.fold} · One example only; overall errors are in the evaluation table.</small></div>;
}

function AftPredictionExample({ example }: { example: MetricRow }) {
  return <div className="panel example-panel"><div className="panel-heading"><div><span className="eyebrow">Held-out AFT example · OOF</span><h3>Conditional lifetime output</h3></div><span className="outline-chip">Median estimate</span></div><p>The example retains its censor indicator. AFT point-cycle calibration is weak early in life; inspect the landmark scores before interpreting the value.</p><div className="example-grid four"><div><span>Cell · landmark</span><strong>{example.cell_id} · {example.landmark_cycle}</strong></div><div><span>Observed/censor time</span><strong>{fmt(example.actual_time, 0)} cycles</strong></div><div><span>Event observed</span><strong>{Number(example.event) === 1 ? 'Yes' : 'No · censored'}</strong></div><div className="example-pred"><span>OOF median total life</span><strong>{fmt(example.predicted_total_life, 0)} cycles</strong></div></div><small className="example-foot">Fold {example.fold} · One cell example from `results/predictions/matr_hybrid_aft_landmark_oof.csv`.</small></div>;
}

const evaluationOptions = ['MATR SoH', 'MATR RUL · 50 cycles', 'MATR RUL · 100 cycles', 'MATR RUL · 200 cycles', 'MATR RUL · 400 cycles', 'Early-life · 50 cycles', 'Early-life · 100 cycles', 'Early-life · 150 cycles', 'NASA SoH', 'NASA RUL', 'Mendeley supplementary SoH', 'Cross-domain SoH', 'Synthetic anomaly'];

function EvaluationSection() {
  const [selected, setSelected] = useState(evaluationOptions[2]);
  const [metric, setMetric] = useState<'mae' | 'rmse' | 'r2' | 'precision' | 'recall' | 'f1' | 'pr_auc'>('mae');
  const [trainingPhase, setTrainingPhase] = useState<'autoencoder' | 'deepsurv'>('autoencoder');
  const [shapChoice, setShapChoice] = useState('MATR SoH XGBoost');
  const rows = useMemo(() => evaluationRows(selected), [selected]);
  const isR2 = metric === 'r2';
  const isAnomaly = selected === 'Synthetic anomaly';
  const metricChoices = isAnomaly ? ['precision', 'recall', 'f1', 'pr_auc'] as const : ['mae', 'rmse', 'r2'] as const;
  const effectiveMetric = metricChoices.some((value) => value === metric) ? metric : (isAnomaly ? 'f1' : 'mae');
  const chartRows = rows.filter((item) => Number.isFinite(item[effectiveMetric])).map((item) => ({ name: shortName(item.model), score: num(item[effectiveMetric]), full: item.model, n: item.n }));
  const trainRows = data.trainingSeries.filter((row) => row.phase === trainingPhase && row[trainingPhase === 'autoencoder' ? 'train_masked_mse' : 'train_cox_npll'] != null);
  const shapRows = data.shap.filter((row) => row.model === shapChoice).slice(0, 8).map((row) => ({ feature: row.feature, value: num(row.mean_abs_shap) }));
  return <section className="page-section" id="evaluation">
    <SectionHeading number="06" eyebrow="Experimental results" title="Compare models on the target they were built for" body="Switch the score view to compare matching tasks and validation cohorts. The chart and table use stored repository metrics." />
    <div className="evaluation-controls panel"><div className="select-wrap"><span className="eyebrow">Evaluation slice</span><select value={selected} onChange={(event) => { const value = event.target.value; setSelected(value); if (value === 'Synthetic anomaly') setMetric('f1'); else if (metric === 'precision' || metric === 'recall' || metric === 'f1' || metric === 'pr_auc') setMetric('mae'); }}>{evaluationOptions.map((item) => <option key={item}>{item}</option>)}</select><ChevronDown size={15} /></div><div className="metric-switch"><span>Chart metric</span>{metricChoices.map((item) => <button key={item} className={effectiveMetric === item ? 'active' : ''} onClick={() => setMetric(item)}>{item.toUpperCase()}</button>)}</div><span className="split-chip"><ShieldCheck size={14} /> Cell / battery grouped validation</span></div>
    <div className="results-grid"><div className="panel score-chart-panel"><div className="panel-heading"><div><span className="eyebrow">Out-of-fold scores</span><h3>{selected}</h3></div><span className="outline-chip">{isAnomaly || isR2 ? 'Higher is better' : 'Lower is better'}</span></div><div className="chart-area score-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartRows} layout="vertical" margin={{ top: 5, right: 26, left: 18, bottom: 5 }}><CartesianGrid stroke="#26313b" horizontal={false} /><XAxis type="number" tick={{ fill: '#8493a2', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="name" width={120} tick={{ fill: '#b8c5d1', fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="score" name={effectiveMetric.toUpperCase()} radius={[0, 5, 5, 0]}>{chartRows.map((row, index) => <Cell key={row.full} fill={row.full.includes('PhysicsProtocol') ? '#b5e47d' : COLORS[index % COLORS.length]} />)}</Bar></BarChart></ResponsiveContainer></div><p className="chart-footnote">{isAnomaly ? 'Synthetic corruption labels only; do not interpret as real sensor-fault validation.' : isR2 ? 'R² can be negative when predictions are worse than a constant mean estimate.' : 'Error units follow the selected target. Different datasets and label definitions are not pooled.'}</p></div>
      <div className="panel metric-table-panel"><div className="panel-heading"><div><span className="eyebrow">Score register</span><h3>Actual evaluation rows</h3></div><Table2 size={17} /></div><div className="table-scroll"><table><thead>{isAnomaly ? <tr><th>Detector</th><th>n</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th><th>TN / FP / FN / TP</th></tr> : <tr><th>Model</th><th>n</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>}</thead><tbody>{rows.map((row, index) => <tr key={`${row.model}-${index}`} className={String(row.model).includes('PhysicsProtocol') ? 'hybrid-row' : ''}><td><span className="table-model-mark" />{row.model}</td><td>{row.n ?? '—'}</td>{isAnomaly ? <><td>{fmt(row.precision, 3)}</td><td>{fmt(row.recall, 3)}</td><td>{fmt(row.f1, 3)}</td><td>{fmt(row.pr_auc, 3)}</td><td className="matrix-cell">{formatConfusion(row.confusion_matrix_tn_fp_fn_tp)}</td></> : <><td>{fmt(row.mae, 3)}</td><td>{fmt(row.rmse, 3)}</td><td>{fmt(row.r2, 3)}</td></>}</tr>)}</tbody></table>{rows.length === 0 && <div className="empty-state">No numeric score is recorded for this slice.</div>}</div></div></div>
    <div className="analytics-grid"><div className="panel analytics-panel"><div className="panel-heading"><div><span className="eyebrow">Recorded training trace</span><h3>{trainingPhase === 'autoencoder' ? 'Masked reconstruction loss' : 'DeepSurv Cox loss'}</h3></div><div className="filter-pills compact">{(['autoencoder','deepsurv'] as const).map((phase) => <button key={phase} className={trainingPhase === phase ? 'active' : ''} onClick={() => setTrainingPhase(phase)}>{phase === 'autoencoder' ? 'Autoencoder' : 'DeepSurv'}</button>)}</div></div><div className="chart-area training-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={trainRows} margin={{ top: 10, right: 18, left: -20, bottom: 0 }}><CartesianGrid stroke="#26313b" vertical={false} /><XAxis dataKey="epoch" tick={{ fill: '#8493a2', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: '#8493a2', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Line type="monotone" dataKey={trainingPhase === 'autoencoder' ? 'train_masked_mse' : 'train_cox_npll'} name={trainingPhase === 'autoencoder' ? 'Mean masked reconstruction MSE' : 'Mean Cox negative log partial likelihood'} stroke="#b5e47d" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div><div className="chart-footnote">Epoch values are averaged across logged folds. Training logs contain no validation-loss series; plot shows training values only.</div></div>
      <div className="panel analytics-panel shap-panel"><div className="panel-heading"><div><span className="eyebrow">Computed SHAP values</span><h3>Feature attribution comparison</h3></div><select className="mini-select" value={shapChoice} onChange={(event) => setShapChoice(event.target.value)}>{['MATR SoH XGBoost','MATR SoH CatBoost','MATR RUL XGBoost','MATR RUL CatBoost','NASA SoH XGBoost','NASA SoH CatBoost'].map((value) => <option key={value}>{value}</option>)}</select></div><div className="chart-area shap-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={shapRows} layout="vertical" margin={{ top: 4, right: 18, left: 18, bottom: 2 }}><CartesianGrid stroke="#26313b" horizontal={false} /><XAxis type="number" tick={{ fill: '#8493a2', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="feature" width={148} tick={{ fill: '#b8c5d1', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="value" name="mean |SHAP|" fill="#74c7b1" radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div><div className="chart-footnote">Attribution values describe this fitted model and feature set; they are not causal effects or predicted targets. The protocol hybrid has no recorded SHAP file.</div></div></div>
    <div className="cross-anomaly-grid"><CrossDomainPanel /><AnomalyPanel /></div>
    <div className="section-endnote"><span>06 / 07</span><span>Actual scores are snapshot values. Deep model examples and training traces are offline evaluation records, not a live inference service.</span></div>
  </section>;
}

function MetricsSection() {
  const targets = [
    { symbol: 'SoH', title: 'State of health', type: 'Continuous target · %', body: 'Capacity-health estimate relative to the dataset’s documented reference. MATR predictors exclude discharge capacity.', color: 'green' },
    { symbol: 'RUL', title: 'Remaining useful life', type: 'Continuous target · cycles', body: 'Remaining cycles from an observed landmark. Inputs are limited to measurements available by that cycle.', color: 'blue' },
    { symbol: 'Life', title: 'Total cycle life', type: 'Continuous target · cycles', body: 'Eventual cycle life estimated from the first 50, 100, or 150 measured cycles on complete EOL cells.', color: 'amber' },
    { symbol: 'Risk', title: 'Relative survival risk', type: 'Scalar score · ranking', body: 'DeepSurv emits relative log-risk. It is not a calibrated probability or a direct cycle-specific RUL estimate.', color: 'purple' },
    { symbol: 'Q', title: 'Sensor-quality score', type: 'Derived score · configured scale', body: 'Rule-based signal quality evidence feeds the SensorTrust gate; it is not a learned battery-health target.', color: 'teal' },
    { symbol: 'A', title: 'Anomaly score', type: 'Derived score · detector-specific', body: 'Reconstruction distance or detector score is thresholded. Fault labels in reported tests are synthetic.', color: 'red' },
  ];
  const metrics = [
    ['MAE', 'Mean absolute error', 'Average absolute prediction miss; same unit as the target. Lower is better.'],
    ['RMSE', 'Root mean squared error', 'Penalizes large residuals more strongly than MAE. Same unit as target.'],
    ['R²', 'Coefficient of determination', 'Variance explained against a mean baseline; can be negative. Higher is better.'],
    ['C-index', 'Concordance index', 'Measures survival-risk ranking for comparable event pairs; not point accuracy.'],
    ['F1 / PR-AUC', 'Anomaly detection scores', 'Precision-recall tradeoff and ranking quality under injected synthetic faults.'],
  ];
  return <section className="page-section" id="metrics">
    <SectionHeading number="05" eyebrow="Targets, outputs & evaluation metrics" title="What the models estimate—and how they are scored" body="Predicted targets, derived scores, and evaluation metrics are different quantities. Select a target card, then compare its evaluation measure." />
    <div className="target-grid">{targets.map((target) => <article className={`target-card ${target.color}`} key={target.symbol}><div className="target-symbol">{target.symbol}</div><div><span>{target.type}</span><h3>{target.title}</h3><p>{target.body}</p></div></article>)}</div>
    <div className="metric-explainer"><div className="metric-explainer-title"><span className="eyebrow">Evaluation metrics · not model targets</span><h3>Read the score in its own units</h3><p>Use regression errors for numeric estimates, concordance for survival ordering, and precision/recall measures for anomaly detection.</p></div><div className="metric-definition-grid">{metrics.map(([label, title, body]) => <div key={label}><strong>{label}</strong><span>{title}</span><p>{body}</p></div>)}</div></div>
    <div className="target-flow"><div><span className="eyebrow">Signal → estimate → decision</span><h3>BatteryMind output chain</h3></div><div className="target-flow-line"><span className="flow-node">Measured cycle signals</span><i>→</i><span className="flow-node lime">SoH / RUL / risk</span><i>→</i><span className="flow-node teal">Trust evidence</span><i>→</i><span className="flow-node amber">PREDICT · VERIFY · ABSTAIN</span></div><p>Decision outputs are gated by quality and evidence rules; the repository does not expose a live prediction endpoint.</p></div>
    <div className="section-endnote"><span>05 / 07</span><span>SHAP feature attribution is available for selected baseline tree models; it is not interpreted as causal importance.</span></div>
  </section>;
}

function shortName(value: string) { return value.replace('PhysicsProtocol_', 'Hybrid · ').replace('_PointHead', '').replace('History_XGBoost', 'History XGB').replace('PhysicsProtocol_XGBoost_AFT', 'Hybrid · XGB AFT'); }

function formatConfusion(value: unknown) {
  if (typeof value !== 'string') return '—';
  try { return JSON.parse(value).flat().join(' / '); } catch { return '—'; }
}

function evaluationRows(selection: string): (MetricRow & { n?: number })[] {
  if (selection === 'MATR SoH') {
    const base = data.matrSohScores.filter((row) => row.status === 'evaluated' && ['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'].includes(row.model)).map((r) => ({ model: r.model, n: r.n_records, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
    const h = data.hybridScores.find((row) => row.task === 'soh');
    if (h) base.push({ model: 'PhysicsProtocolHistory_XGBoost', n: 99198, mae: h.mae, rmse: h.rmse, r2: h.r2 });
    return base;
  }
  if (selection.startsWith('MATR RUL')) {
    const cutoff = Number(selection.match(/\d+/)?.[0]);
    const base = data.matrRulScores.filter((row) => row.status === 'evaluated' && num(row.cutoff_requested_cycles) === cutoff && ['LinearRegression','Ridge','RandomForest','ExtraTrees','CatBoost','XGBoost'].includes(row.model)).map((r) => ({ model: r.model, n: r.n_valid_predictions, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
    const hybrids = data.hybridScores.filter((row) => row.task === 'rul_point' && num(row.landmark_cycle) === cutoff).map((r) => ({ model: r.model, n: r.n_cells, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
    return [...base, ...hybrids];
  }
  if (selection.startsWith('Early-life')) {
    const window = Number(selection.match(/\d+/)?.[0]);
    const base = data.earlyLifeScores.filter((row) => row.status === 'trained' && num(row.observation_window_cycles) === window).map((r) => ({ model: r.model, n: r.n_cells, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
    const hybrids = data.hybridScores.filter((row) => row.task === 'early_life_point' && num(row.landmark_cycle) === window).map((r) => ({ model: r.model, n: r.n_cells, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
    return [...base, ...hybrids];
  }
  if (selection === 'NASA SoH' || selection === 'NASA RUL') {
    const task = selection === 'NASA SoH' ? 'soh' : 'rul';
    return data.nasaScores.filter((row) => row.task === task && row.run_origin === 'phase2_new' && row.status === 'trained').map((r) => ({ model: r.model, n: r.n_records, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
  }
  if (selection === 'Mendeley supplementary SoH') return data.legacyModelStatus.filter((row) => row.dataset === 'Mendeley' && row.task === 'mendeley_supplementary_soh' && row.status === 'trained').map((r) => ({ model: r.model, n: r.n_records, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
  if (selection === 'Cross-domain SoH') return data.crossDatasetScores.filter((r) => r.task === 'NASA_to_MATR_SoH').map((r) => ({ model: r.model, n: r.n_records, mae: r.mae, rmse: r.rmse, r2: r.r2 }));
  if (selection === 'Synthetic anomaly') return data.anomalyScores.filter((row) => row.status === 'retained_phase2_synthetic_evaluation').map((r) => ({ model: r.model, n: r.n_records, mae: null, rmse: null, r2: null, precision: r.precision, recall: r.recall, f1: r.f1, pr_auc: r.pr_auc, confusion_matrix_tn_fp_fn_tp: r.confusion_matrix_tn_fp_fn_tp }));
  return [];
}

function CrossDomainPanel() {
  const rows = data.crossDatasetScores.filter((row) => row.task === 'NASA_to_MATR_SoH');
  return <div className="panel side-result-panel"><div className="panel-heading"><div><span className="eyebrow">External domain check</span><h3>NASA → MATR SoH</h3></div><ExternalLink size={15} /></div><div className="domain-stat"><strong>{rows.length ? fmt(Math.min(...rows.map((r) => num(r.r2))), 1) : '—'}</strong><span>lowest recorded R² across mapped models</span></div><div className="domain-note">All mapped model R² values are negative. This reflects substantial feature/label domain mismatch, not chemistry-isolated evidence.</div><div className="domain-models">{rows.slice(0, 4).map((row) => <div key={row.model}><span>{row.model}</span><b>R² {fmt(row.r2, 2)}</b></div>)}</div></div>;
}

function AnomalyPanel() {
  const rows = data.anomalyScores.filter((row) => row.status === 'retained_phase2_synthetic_evaluation').slice(0, 3);
  return <div className="panel side-result-panel"><div className="panel-heading"><div><span className="eyebrow">Anomaly detection</span><h3>Controlled corruption only</h3></div><ShieldCheck size={16} /></div><div className="anomaly-cards">{rows.map((row) => <div key={row.model}><span>{row.model}</span><strong>F1 {fmt(row.f1, 3)}</strong><small>PR-AUC {fmt(row.pr_auc, 3)} · n={num(row.n_records)}</small></div>)}</div><p className="chart-footnote">Labels are synthetic sensor faults on copied source measurements. They do not establish real-world fault-detection performance.</p></div>;
}

function EvidenceSection() {
  const [open, setOpen] = useState('Target vs metric');
  const evidence = [
    { title: 'Target vs metric', text: 'SoH, RUL, lifetime, event status, and anomaly score are model targets or outputs. MAE, RMSE, R², F1, PR-AUC, and C-index evaluate those outputs; they are not additional predictions.' },
    { title: 'Censoring and event definition', text: 'MATR survival retains 81 right-censored cells. Event time is observed EOL under the project’s documented 0.88 Ah threshold. NASA and Mendeley definitions are not pooled with MATR.' },
    { title: 'Architecture evidence', text: 'The CNN-LSTM/DeepSurv layer diagram is reconstructed from executable PyTorch definitions and run configuration. Boosted-tree diagrams represent algorithm flow; actual fitted tree topologies are not available. Hybrid feature importance is not presented as SHAP.' },
    { title: 'Available examples', text: 'The model explorer uses a real OOF prediction row and labels it as offline held-out evidence. No live inference API, production endpoint, or field telemetry is present in the repository.' },
  ];
  return <section className="page-section evidence-section" id="evidence">
    <SectionHeading number="07" eyebrow="Evidence & limitations" title="A useful review starts with what the data cannot show" body="The interface keeps implementation status, evaluation evidence, and research limits visible alongside scores." />
    <div className="evidence-layout"><div className="panel accordion-panel">{evidence.map((item) => <div className={`evidence-item ${open === item.title ? 'open' : ''}`} key={item.title}><button onClick={() => setOpen(open === item.title ? '' : item.title)}><span>{item.title}</span>{open === item.title ? <ChevronDown size={17} /> : <ChevronRight size={17} />}</button>{open === item.title && <p>{item.text}</p>}</div>)}</div><div className="panel sources-panel"><div className="panel-heading"><div><span className="eyebrow">Source traceability</span><h3>Repository evidence map</h3></div><FileSearch size={17} /></div><div className="source-list">{data.sources.map((item, index) => <div key={item.path}><span>{String(index + 1).padStart(2, '0')}</span><div><strong>{item.label}</strong><code>{item.path}</code></div><span className="source-check">✓</span></div>)}</div><div className="snapshot-note"><span className="status-dot" /><span>Dashboard reads compact summaries generated from these files. Raw datasets and trained weights remain in the project workspace.</span></div></div></div>
    <div className="limitation-banner"><div className="warning-marker">!</div><div><strong>Research POC — not a field-validated battery-management system</strong><p>All observed MATR failures are from one batch; cross-domain performance is poor; the anomaly labels are synthetic; and uncertainty calibration is not established for the hybrid AFT output.</p></div><button onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>Return to overview <ChevronRight size={14} /></button></div>
    <div className="section-endnote"><span>07 / 07</span><span>For full provenance and run details, open the repository reports listed in the knowledge map.</span></div>
  </section>;
}

export default App;
