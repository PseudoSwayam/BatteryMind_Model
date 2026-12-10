import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import {
  Activity, ArrowDownRight, ArrowUpRight, BatteryCharging, BookOpen, FlaskConical,
  BrainCircuit, ChevronDown, ChevronRight, CircleHelp, Cpu, Database,
  ExternalLink, FileSearch, Gauge, GitBranch, Layers3, Menu,
  Network, Search, ShieldCheck, Table2, X,
} from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import snapshotJson from './data/projectData.json';
import { modelCatalog } from './data/models';
import { ArchitectureDiagram } from './components/ArchitectureDiagram';
import ModelPlayground from './components/ModelPlayground';
import type { MetricRow, ModelSpec, ProjectSnapshot } from './types/project';

const data = snapshotJson as unknown as ProjectSnapshot;
const BatteryHeroScene = lazy(() => import('../gl/index').then(({ GL }) => ({ default: GL })));
const nav = [
  { id: 'problem', label: 'Problem Faced', icon: CircleHelp },
  { id: 'models', label: 'Model approach', icon: Layers3 },
  { id: 'playground', label: 'Model Playground', icon: FlaskConical },
  { id: 'evaluation', label: 'Results', icon: Activity },
  { id: 'research', label: 'Research details', icon: BookOpen },
];

const num = (value: unknown, fallback = 0) => {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};
const fmt = (value: unknown, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : '—';
const COLORS = ['#92704d', '#b28c5d', '#c9a875', '#8d806b', '#a89479', '#d1b88d', '#786b5b'];

function App() {
  const [page, setPage] = useState<'landing' | 'workspace'>('landing');
  const [active, setActive] = useState('problem');
  const [mobileNav, setMobileNav] = useState(false);
  useEffect(() => {
    if (page !== 'workspace') return;
    const observer = new IntersectionObserver((entries) => {
      const current = entries.find((entry) => entry.isIntersecting);
      if (current?.target instanceof HTMLElement) setActive(current.target.id);
    }, { rootMargin: '-25% 0px -60% 0px', threshold: 0.05 });
    document.querySelectorAll<HTMLElement>('.page-section[id]').forEach((section) => observer.observe(section));
    return () => observer.disconnect();
  }, [page]);
  const navigate = (id: string) => {
    setActive(id);
    setMobileNav(false);
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  const handleGetStarted = () => {
    setPage('workspace');
    setActive('problem');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  if (page === 'landing') {
    return <main className="main-area" style={{ marginLeft: 0 }}>
      <OverviewSection onGetStarted={handleGetStarted} />
    </main>;
  }

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? 'open' : ''}`}>
      <div className="brand" onClick={() => setPage('landing')} style={{ cursor: 'pointer' }} title="Back to Landing Page"><div className="brand-mark"><BatteryCharging size={21} /></div><div><strong>OJAS</strong><span>BATTERY MODEL SHOWCASE</span></div><button className="mobile-close" onClick={(e) => { e.stopPropagation(); setMobileNav(false); }} aria-label="Close navigation"><X size={18} /></button></div>
      <div className="side-label">BATTERY HEALTH RESEARCH</div>
      <div className="project-switch"><div className="project-orb">OJ</div><div><strong>OJAS</strong><span>Model showcase</span></div><ChevronDown size={15} /></div>
      <div className="side-label nav-label">EXPLORE</div>
      <nav aria-label="Dashboard sections">
        {nav.map(({ id, label, icon: Icon }) => <button className={`nav-link ${active === id ? 'selected' : ''}`} key={id} onClick={() => navigate(id)}>
          <Icon size={17} strokeWidth={1.8} /><span>{label}</span>{active === id && <span className="nav-indicator" />}
        </button>)}
      </nav>
      <div className="sidebar-spacer" />
      <div className="sidebar-edition"><span className="status-dot" /><div><strong>Research prototype</strong><span>Offline evaluation snapshot</span></div></div>
      <div className="sidebar-foot"><span>Battery health · lifetime · trust</span><span className="foot-version">POC</span></div>
    </aside>

    {mobileNav && <button className="scrim" aria-label="Close menu" onClick={() => setMobileNav(false)} />}
    <main className="main-area">
      <header className="topbar">
        <button className="mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={20} /></button>
        <div className="breadcrumb"><span>OJAS</span><ChevronRight size={14} /><strong>{nav.find((item) => item.id === active)?.label ?? 'Overview'}</strong></div>
        <div className="topbar-actions"><span className="offline-pill"><span /> Research prototype</span><button className="icon-button" title="About this research" onClick={() => navigate('research')}><CircleHelp size={17} /></button></div>
      </header>
      <div className="content-wrap">
        <ProblemSection />
        <ModelSection />
        <ModelPlayground />
        <EvaluationSection />
        <ResearchSection />
        <footer className="page-footer"><div className="brand-mark small"><BatteryCharging size={15} /></div><span>OJAS · model showcase</span><span className="footer-divider" /> <span>Results from offline research evaluation</span><button onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>Back to top ↑</button></footer>
      </div>
    </main>
  </div>;
}

function SectionHeading({ eyebrow, title, body, number }: { eyebrow: string; title: string; body?: string; number: string }) {
  return <div className="section-heading"><div className="section-number">{number}</div><div><span className="eyebrow">{eyebrow}</span><h2>{title}</h2>{body && <p>{body}</p>}</div></div>;
}

function OverviewSection({ onGetStarted }: { onGetStarted: () => void }) {
  return <section className="page-section overview-section" id="overview" style={{ minHeight: '100vh' }}>
    <div className="landing-particle-field"><Suspense fallback={<div className="particle-field-fallback" />}><BatteryHeroScene /></Suspense></div>
    <div className="landing-hero-copy">
      <img className="ojas-hero-logo" src="/OJAS_logo.png" alt="OJAS — ओजस, the vitality of a battery" />
      <div className="hero-kicker"><span className="kicker-dot" /> BATTERY HEALTH · LIFETIME · TRUST</div>
      <h1>The Vitality of a <span>Battery</span></h1>
      <p>OJAS helps battery researchers and fleet teams estimate State of Health, Remaining Useful Life, and early-life lifetime—then review sensor quality, uncertainty, and evidence before acting.</p>
      <div className="hero-actions"><button className="primary-button" onClick={onGetStarted}><Layers3 size={16} /> Get Started <ArrowDownRight size={15} /></button></div>
      <div className="landing-proof"><span className="status-dot" /> 124 MATR research cells <i /> Cell-wise offline evaluation</div>
    </div>
  </section>;
}

function ProblemSection() {
  return <section className="page-section" id="problem">
    <SectionHeading number="01" eyebrow="Problem Faced" title="Why standard battery lifetime models fall short" body="Predicting Remaining Useful Life (RUL) and State of Health (SOH) from early cycling data faces three core challenges that cause standard regressors to fail in practice." />
    <div className="model-showcase-grid">
      <article className="model-showcase-card"><span className="showcase-count">01 · RIGHT-CENSORED CELLS</span><div className="showcase-card-icon"><Database size={20} /></div><h3>Incomplete end-of-life labels</h3><p>In real-world and lab cohorts (81 of 124 MATR cells), testing stops before cells reach 80% SOH. Standard regression discards these cells, losing most of the dataset.</p><div className="showcase-value"><strong>Impact</strong><span>Selection bias and severe under-training on long-lived cells.</span></div></article>
      <article className="model-showcase-card featured"><span className="showcase-count">02 · PROTOCOL &amp; DOMAIN SHIFT</span><div className="showcase-card-icon"><Activity size={20} /></div><h3>Non-linear knee points &amp; charging regimes</h3><p>Fast-charging protocols alter capacity-fade curvature and trigger sudden knee points. Cycle-summary baselines miss early-life trajectory dynamics.</p><div className="showcase-value"><strong>Impact</strong><span>High RUL error when extrapolating to unseen charging protocols.</span></div></article>
      <article className="model-showcase-card"><span className="showcase-count">03 · SENSOR RELIABILITY</span><div className="showcase-card-icon"><ShieldCheck size={20} /></div><h3>Unverified predictions under faults</h3><p>Temperature spikes, voltage dropouts, or out-of-distribution cells can corrupt point estimates without warning operators.</p><div className="showcase-value"><strong>Impact</strong><span>Need for calibrated uncertainty and evidence-gated abstention.</span></div></article>
    </div>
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
  const [liveDatasets, setLiveDatasets] = useState<Array<{id:string;name:string;cells:number;observed_eol:number;right_censored:number;cycle_records:number;eol_threshold_ah:number;cohort:string;input:string}>>([]);
  const [datasetApiState, setDatasetApiState] = useState('Loading live dataset manifest…');
  useEffect(() => {
    const api = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://127.0.0.1:8000/api').replace(/\/$/, '');
    fetch(`${api}/datasets`).then(async (response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.json() as typeof liveDatasets;
    }).then((rows) => { setLiveDatasets(rows); setDatasetApiState('Live counts from FastAPI dataset tables'); })
      .catch((error: unknown) => setDatasetApiState(`Live dataset manifest unavailable: ${error instanceof Error ? error.message : 'API error'}. Snapshot values below are reference metadata.`));
  }, []);
  const selected = data.datasets.find((item) => item.id === selectedId) ?? data.datasets[0];
  const liveId = selected.id === 'matr-severson' ? 'matr_published124' : selected.id === 'nasa' ? 'nasa' : '';
  const liveSelected = liveDatasets.find((item) => item.id === liveId);
  const chartData = data.datasets.filter((d) => d.processedRows).map((d) => ({ name: d.name.split(' · ')[0], records: num(d.processedRows), cells: num(d.canonicalCells) }));
  const filtered = selected.schema.filter((row) => row.join(' ').toLowerCase().includes(query.toLowerCase()));
  return <section className="page-section" id="datasets">
    <SectionHeading number="03" eyebrow="Dataset explorer" title="Four sources, deliberately kept apart" body="The main validated experiments use MATR Severson and selected NASA cells. Other sources provide supplementary or exploratory evidence only." />
    <div className="dataset-tabs">{data.datasets.map((item) => <button key={item.id} className={item.id === selectedId ? 'active' : ''} onClick={() => { setSelectedId(item.id); setQuery(''); }}><span>{item.name}</span><small>{item.family}</small></button>)}</div>
    <div className="dataset-layout">
      <div className="panel dataset-summary">
        <div className="dataset-note"><span className="note-mark">API</span><p>{datasetApiState}{liveSelected ? ` · ${liveSelected.cells} cells · ${liveSelected.cycle_records.toLocaleString()} loaded cycle records · ${liveSelected.observed_eol} observed EOL · ${liveSelected.right_censored} censored · EOL ${liveSelected.eol_threshold_ah} Ah` : ''}</p></div>
        <div className="dataset-title-row"><div><span className="eyebrow">{selected.family}</span><h3>{selected.name}</h3></div><span className={`state-pill ${selected.status.includes('Trained') ? 'green' : ''}`}>{selected.status}</span></div>
        <p className="dataset-origin">{selected.origin}</p>
        <div className="dataset-stats">{[
          ['Raw cells / packs', selected.rawCells], ['Canonical cells', selected.canonicalCells], ['Cycle records', selected.processedRows], ['Feature columns', selected.features],
        ].map(([label, value]) => <div key={String(label)}><span>{label}</span><strong>{value === null ? 'Not documented' : Number(value).toLocaleString()}</strong></div>)}</div>
        {selected.id === 'matr-severson' && <div className="event-censor"><div><span>Observed EOL events</span><strong>43</strong></div><div className="event-track"><i /></div><div><span>Right-censored cells</span><strong>81</strong></div></div>}
        <div className="dataset-note"><span className="note-mark">i</span><p>{selected.note}</p></div>
        <div className="source-line"><FileSearch size={14} /> Evidence <code>{selected.source}</code></div>
      </div>
      <div className="panel records-panel"><div className="panel-heading"><div><span className="eyebrow">Processed cohort scale</span><h3>Records in modeling tables</h3></div><span className="muted-label">Actual repository counts</span></div><div className="chart-area records-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 12, right: 8, left: -18, bottom: 3 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="name" tick={{ fill: '#9b8a76', fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(v) => v >= 1000 ? `${Math.round(v / 1000)}k` : String(v)} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="records" name="processed cycle rows" radius={[5, 5, 0, 0]}>{chartData.map((_, index) => <Cell key={index} fill={COLORS[index % COLORS.length]} />)}</Bar></BarChart></ResponsiveContainer></div><div className="chart-footnote">MATR diagnostic data has no unified processed row count. Mendeley is one pack sequence, not 3,000 independent batteries.</div></div>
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
  const [selectedId, setSelectedId] = useState('cpdt-rul');
  const available = modelCatalog.filter((model) => category === 'All' || model.category === category);
  const selected = modelCatalog.find((model) => model.id === selectedId) ?? modelCatalog[0];
  const selectCategory = (value: typeof category) => { setCategory(value); const first = modelCatalog.find((item) => value === 'All' || item.category === value); if (first) setSelectedId(first.id); };
  return <section className="page-section" id="models">
    <SectionHeading number="02" eyebrow="The model approach" title="Three ideas for more trustworthy estimates" body="The research compares familiar baselines with models that learn battery history, charging behavior, and sensor reliability." />
    <div className="model-showcase-grid">
      <article className="model-showcase-card"><span className="showcase-count">01 · CPDT-RUL NOVELTY</span><div className="showcase-card-icon"><BrainCircuit size={20} /></div><h3>Censor-Aware Physics-Informed Trajectory</h3><p>CPDT-RUL jointly models continuous-time capacity degradation trajectories and right-censored survival likelihoods, learning from both observed-EOL and censored cells.</p><div className="showcase-value"><strong>Why it matters</strong><span>Preserves censored battery histories and calibrates RUL uncertainty with physics-informed priors.</span></div></article>
      <article className="model-showcase-card featured"><span className="showcase-count">02 · USE CHARGING CONTEXT</span><div className="showcase-card-icon"><Activity size={20} /></div><h3>Protocol-aware hybrid prediction</h3><p>Combines early measured history with voltage-capacity curve shape and charging-protocol descriptors.</p><div className="showcase-value"><strong>Measured head-to-head · 100-cycle RUL</strong><span>Both Ridge and CatBoost hybrid heads are shown beside standard baselines on the same cell-fold manifest. Open the matched comparison in Results; the event cohort is small, so the paired uncertainty is shown with the scores.</span></div></article>
      <article className="model-showcase-card"><span className="showcase-count">03 · CHECK THE EVIDENCE</span><div className="showcase-card-icon"><ShieldCheck size={20} /></div><h3>Sensor trust and decision gating</h3><p>Quality checks and anomaly evidence inform when the system should predict, flag, verify, or abstain.</p><div className="showcase-value"><strong>Why it matters</strong><span>An estimate can be withheld when supporting evidence is weak.</span></div></article>
    </div>
    <div className="baseline-note"><span className="baseline-note-mark"><Layers3 size={16} /></span><p><strong>Baselines keep the comparison honest.</strong> Ridge, Random Forest, Extra Trees, CatBoost, and XGBoost show whether added model complexity improves a specific task.</p></div>
    <details className="research-accordion model-detail-accordion">
      <summary><span><strong>Explore individual models</strong><small>Architecture diagrams, sample outputs, training details, and source files</small></span><ChevronDown size={17} /></summary>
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
      <div className="section-endnote"><span>MODEL DETAIL</span><span>Trained model diagrams follow executable code; tree diagrams show algorithm flow, not fitted tree structure.</span></div>
    </details>
    <div className="section-endnote"><span>02 / 04</span><span>Reported gains are task-specific and still need validation on new batches.</span></div>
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
  const historicalRulSnapshot = selected.startsWith('MATR RUL');
  const metricChoices = isAnomaly ? ['precision', 'recall', 'f1', 'pr_auc'] as const : ['mae', 'rmse', 'r2'] as const;
  const effectiveMetric = metricChoices.some((value) => value === metric) ? metric : (isAnomaly ? 'f1' : 'mae');
  const chartRows = rows.filter((item) => Number.isFinite(item[effectiveMetric])).map((item) => ({ name: shortName(item.model), score: num(item[effectiveMetric]), full: item.model, n: item.n }));
  const trainRows = data.trainingSeries.filter((row) => row.phase === trainingPhase && row[trainingPhase === 'autoencoder' ? 'train_masked_mse' : 'train_cox_npll'] != null);
  const shapRows = data.shap.filter((row) => row.model === shapChoice).slice(0, 8).map((row) => ({ feature: row.feature, value: num(row.mean_abs_shap) }));
  return <section className="page-section" id="evaluation">
    <SectionHeading number="03" eyebrow="Measured results" title="See where the models help—and where they do not" body="Compare like-for-like tasks using stored held-out results. Choose an evaluation below to see model scores for that specific dataset and target." />
    <ResearchEvaluationPanel />
    <div className="evaluation-controls panel"><div className="select-wrap"><span className="eyebrow">Evaluation slice</span><select value={selected} onChange={(event) => { const value = event.target.value; setSelected(value); if (value === 'Synthetic anomaly') setMetric('f1'); else if (metric === 'precision' || metric === 'recall' || metric === 'f1' || metric === 'pr_auc') setMetric('mae'); }}>{evaluationOptions.map((item) => <option key={item}>{item}</option>)}</select><ChevronDown size={15} /></div><div className="metric-switch"><span>Chart metric</span>{metricChoices.map((item) => <button key={item} className={effectiveMetric === item ? 'active' : ''} onClick={() => setMetric(item)}>{item.toUpperCase()}</button>)}</div><span className="split-chip"><ShieldCheck size={14} /> Cell / battery grouped validation</span></div>
    {historicalRulSnapshot && <div className="research-api-state">This is a retained earlier evaluation snapshot. Its training and fold setup differs from the current matched-fold registry above; use <strong>Matched RUL benchmark</strong> and <strong>Hybrid head-to-head</strong> for the standardized comparison.</div>}
    <div className="results-grid"><div className="panel score-chart-panel"><div className="panel-heading"><div><span className="eyebrow">Out-of-fold scores</span><h3>{selected}</h3></div><span className="outline-chip">{isAnomaly || isR2 ? 'Higher is better' : 'Lower is better'}</span></div><div className="chart-area score-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartRows} layout="vertical" margin={{ top: 5, right: 26, left: 18, bottom: 5 }}><CartesianGrid stroke="#e4d9ca" horizontal={false} /><XAxis type="number" tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="name" width={120} tick={{ fill: '#796852', fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="score" name={effectiveMetric.toUpperCase()} radius={[0, 5, 5, 0]}>{chartRows.map((row, index) => <Cell key={row.full} fill={row.full.includes('PhysicsProtocol') ? '#9a7955' : COLORS[index % COLORS.length]} />)}</Bar></BarChart></ResponsiveContainer></div><p className="chart-footnote">{isAnomaly ? 'Synthetic corruption labels only; do not interpret as real sensor-fault validation.' : isR2 ? 'R² can be negative when predictions are worse than a constant mean estimate.' : 'Error units follow the selected target. Different datasets and label definitions are not pooled.'}</p></div></div>
    <details className="research-accordion results-detail-accordion"><summary><span><strong>View all model scores</strong><small>Detailed errors and sample counts for the selected evaluation</small></span><ChevronDown size={17} /></summary>
      <div className="panel metric-table-panel"><div className="panel-heading"><div><span className="eyebrow">Score register</span><h3>Actual evaluation rows</h3></div><Table2 size={17} /></div><div className="table-scroll"><table><thead>{isAnomaly ? <tr><th>Detector</th><th>n</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th><th>TN / FP / FN / TP</th></tr> : <tr><th>Model</th><th>n</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>}</thead><tbody>{rows.map((row, index) => <tr key={`${row.model}-${index}`} className={String(row.model).includes('PhysicsProtocol') ? 'hybrid-row' : ''}><td><span className="table-model-mark" />{row.model}</td><td>{row.n ?? '—'}</td>{isAnomaly ? <><td>{fmt(row.precision, 3)}</td><td>{fmt(row.recall, 3)}</td><td>{fmt(row.f1, 3)}</td><td>{fmt(row.pr_auc, 3)}</td><td className="matrix-cell">{formatConfusion(row.confusion_matrix_tn_fp_fn_tp)}</td></> : <><td>{fmt(row.mae, 3)}</td><td>{fmt(row.rmse, 3)}</td><td>{fmt(row.r2, 3)}</td></>}</tr>)}</tbody></table>{rows.length === 0 && <div className="empty-state">No numeric score is recorded for this slice.</div>}</div></div>
    </details>
    <details className="research-accordion results-detail-accordion"><summary><span><strong>More research evidence</strong><small>Training progress, feature attribution, cross-dataset checks, and simulated sensor faults</small></span><ChevronDown size={17} /></summary><div className="analytics-grid"><div className="panel analytics-panel"><div className="panel-heading"><div><span className="eyebrow">Recorded training trace</span><h3>{trainingPhase === 'autoencoder' ? 'Masked reconstruction loss' : 'DeepSurv Cox loss'}</h3></div><div className="filter-pills compact">{(['autoencoder','deepsurv'] as const).map((phase) => <button key={phase} className={trainingPhase === phase ? 'active' : ''} onClick={() => setTrainingPhase(phase)}>{phase === 'autoencoder' ? 'Autoencoder' : 'DeepSurv'}</button>)}</div></div><div className="chart-area training-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={trainRows} margin={{ top: 10, right: 18, left: -20, bottom: 0 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="epoch" tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Line type="monotone" dataKey={trainingPhase === 'autoencoder' ? 'train_masked_mse' : 'train_cox_npll'} name={trainingPhase === 'autoencoder' ? 'Mean masked reconstruction MSE' : 'Mean Cox negative log partial likelihood'} stroke="#9a7955" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div><div className="chart-footnote">Epoch values are averaged across logged folds. Training logs contain no validation-loss series; plot shows training values only.</div></div>
      <div className="panel analytics-panel shap-panel"><div className="panel-heading"><div><span className="eyebrow">Computed SHAP values</span><h3>Feature attribution comparison</h3></div><select className="mini-select" value={shapChoice} onChange={(event) => setShapChoice(event.target.value)}>{['MATR SoH XGBoost','MATR SoH CatBoost','MATR RUL XGBoost','MATR RUL CatBoost','NASA SoH XGBoost','NASA SoH CatBoost'].map((value) => <option key={value}>{value}</option>)}</select></div><div className="chart-area shap-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={shapRows} layout="vertical" margin={{ top: 4, right: 18, left: 18, bottom: 2 }}><CartesianGrid stroke="#e4d9ca" horizontal={false} /><XAxis type="number" tick={{ fill: '#9b8a76', fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="feature" width={148} tick={{ fill: '#796852', fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Bar dataKey="value" name="mean |SHAP|" fill="#92704d" radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div><div className="chart-footnote">Attribution values describe this fitted model and feature set; they are not causal effects or predicted targets. The protocol hybrid has no recorded SHAP file.</div></div></div>
    <div className="cross-anomaly-grid"><CrossDomainPanel /><AnomalyPanel /></div></details>
    <div className="section-endnote"><span>03 / 04</span><span>Results are from offline evaluation. The anomaly test uses simulated faults, not observed field failures.</span></div>
  </section>;
}

type ResearchResultSet = { status: string; source: string; evaluation_status?: string; cohort?: Record<string, unknown>; rows: Record<string, unknown>[] };
type ResearchPayload = { status: string; results?: Record<string, ResearchResultSet> };

function ResearchEvaluationPanel() {
  const [payload, setPayload] = useState<ResearchPayload | null>(null);
  const [error, setError] = useState('');
  const [category, setCategory] = useState('benchmark');
  useEffect(() => {
    const api = ((import.meta.env.VITE_API_BASE_URL as string | undefined) || 'http://127.0.0.1:8000/api').replace(/\/$/, '');
    let active = true;
    fetch(`${api}/research/evaluation`).then(async (response) => {
      if (!response.ok) throw new Error(`Research results API returned HTTP ${response.status}`);
      return await response.json() as ResearchPayload;
    }).then((value) => { if (active) setPayload(value); }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : 'Research results API is unavailable.');
    });
    return () => { active = false; };
  }, []);
  const result = payload?.results?.[category];
  const columns: Record<string, string[]> = {
    benchmark: ['model', 'landmark', 'event_cells', 'censored_cells', 'mae', 'rmse', 'r2', 'mean_fold_mae', 'sd_fold_mae', 'harrell_c_index_all_cells'],
    hybrid_claim: ['model', 'n_event_cells', 'mae', 'rmse', 'r2'],
    hybrid_claim_uncertainty: ['hybrid_model', 'baseline_model', 'paired_event_cells', 'observed_mae_reduction_cycles', 'bootstrap_95pct_low_cycles', 'bootstrap_95pct_high_cycles', 'observed_relative_mae_reduction_percent', 'bootstrap_95pct_low_percent', 'bootstrap_95pct_high_percent'],
    trajectory: ['model', 'family', 'observation_likelihood', 'landmark', 'n_event_cells', 'mae', 'rmse', 'r2', 'best_tree', 'tree_mae', 'baseline_cpdt_mae', 'multiview_mae_mean'],
    survival: ['model', 'landmark', 'folds', 'events_mean', 'uno_c_mean', 'uno_c_sd', 'ibs_mean', 'mean_td_auc', 'supported_horizons_mean'],
    calibration: ['landmark', 'nominal_coverage', 'calibration_event_cells', 'test_event_cells', 'empirical_coverage', 'mean_width_cycles', 'status'],
    ood: ['landmark', 'train_cells', 'calibration_cells', 'test_cells', 'test_in_cohort_flag_rate', 'synthetic_shift_detection_rate'],
    ood_stress: ['landmark', 'scenario', 'n_cells', 'flag_rate', 'mean_score', 'synthetic_label', 'train_cells', 'calibration_cells', 'test_cells'],
    stage_replication: ['model', 'landmark', 'seed_runs', 'mae_mean', 'mae_sd', 'rmse_mean', 'r2_mean'],
    stages: ['model', 'landmark', 'n_event_cells', 'mae', 'rmse', 'r2', 'features'],
  };
  const labels: Record<string, string> = { benchmark: 'Matched RUL benchmark', hybrid_claim: 'Hybrid head-to-head', hybrid_claim_uncertainty: 'Hybrid paired uncertainty', trajectory: 'Trajectory models', survival: 'Survival metrics', calibration: 'RUL intervals', ood: 'OOD screen', ood_stress: 'OOD stress suite', stages: 'Stage features', stage_replication: 'Stage replication' };
  const keys = columns[category] || [];
  const rows = result?.rows ?? [];
  const numeric = (row: Record<string, unknown>, key: string): number | undefined => typeof row[key] === 'number' ? row[key] as number : undefined;
  const chartRows: Array<Record<string, string | number | undefined>> = category === 'benchmark' ? [...new Set(rows.map((row) => Number(row.landmark)))].map((landmark) => { const atCycle = rows.filter((row) => Number(row.landmark) === landmark); return { landmark, cpdt: numeric(atCycle.find((row) => row.model === 'CPDT-RUL_joint') || {}, 'mae'), extraTrees: numeric(atCycle.find((row) => row.model === 'ExtraTrees') || {}, 'mae') }; })
    : category === 'hybrid_claim' ? rows.map((row) => ({ model: String(row.model), mae: numeric(row, 'mae') }))
    : category === 'trajectory' ? rows.filter((row) => row.model === 'power_law__gaussian').map((row) => ({ landmark: Number(row.landmark), tree: numeric(row, 'tree_mae'), cpdt: numeric(row, 'baseline_cpdt_mae'), multiview: numeric(row, 'multiview_mae_mean'), candidate: numeric(row, 'mae') }))
    : category === 'survival' ? [...new Set(rows.map((row) => Number(row.landmark)))].map((landmark) => { const atCycle = rows.filter((row) => Number(row.landmark) === landmark); const mv = atCycle.find((row) => row.model === 'multiview_reference'); const pw = atCycle.find((row) => row.model === 'power_law__gaussian'); return { landmark, multiview: mv ? numeric(mv, 'uno_c_mean') : undefined, powerlaw: pw ? numeric(pw, 'uno_c_mean') : undefined }; })
    : category === 'calibration' ? rows.filter((row) => row.nominal_coverage === 0.9).map((row) => ({ landmark: Number(row.landmark), nominal: numeric(row, 'nominal_coverage'), observed: numeric(row, 'empirical_coverage') }))
    : category === 'ood' ? rows.map((row) => ({ landmark: Number(row.landmark), inCohort: numeric(row, 'test_in_cohort_flag_rate'), synthetic: numeric(row, 'synthetic_shift_detection_rate') }))
    : category === 'ood_stress' ? []
    : [...new Set(rows.map((row) => Number(row.landmark)))].map((landmark) => { const atCycle = rows.filter((row) => Number(row.landmark) === landmark); const base = atCycle.find((row) => row.model === 'base'); const combo = atCycle.find((row) => row.model === 'base_plus_stage'); const stage = atCycle.find((row) => row.model === 'stage_only'); return { landmark, base: base ? numeric(base, 'mae') : undefined, combined: combo ? numeric(combo, 'mae') : undefined, stage: stage ? numeric(stage, 'mae') : undefined }; });
  const cohort = result?.cohort;
  const hybridRidge = category === 'hybrid_claim' ? rows.find((row) => String(row.model).startsWith('PhysicsProtocol_Ridge')) : undefined;
  const hybridBaselineRows = category === 'hybrid_claim' ? rows.filter((row) => !String(row.model).startsWith('PhysicsProtocol_')) : [];
  const bestHybridBaseline = [...hybridBaselineRows].sort((a, b) => Number(a.mae) - Number(b.mae))[0];
  const hybridBootstrap = payload?.results?.hybrid_claim_uncertainty?.rows?.find((row) => row.baseline_model === bestHybridBaseline?.model);
  return <details className="research-accordion research-results-accordion">
    <summary><span><strong>OJAS research evaluation</strong><small>Versioned matched RUL benchmarks, trajectory, survival, calibration, OOD, and stage results loaded from FastAPI</small></span><ChevronDown size={17} /></summary>
    <div className="research-results-body">
      <div className="research-results-toolbar"><div className="research-result-tabs">{Object.entries(labels).map(([key, label]) => <button key={key} className={category === key ? 'active' : ''} onClick={() => setCategory(key)}>{label}</button>)}</div><span className="outline-chip">{result?.evaluation_status === 'offline_evaluation' ? 'Saved offline evaluation' : 'API result'}</span></div>
      {cohort && <p className="research-cohort-note">{String(cohort.cells)} canonical MATR cells · {String(cohort.observed_events)} observed EOL · {String(cohort.right_censored)} right-censored · EOL {String(cohort.eol_threshold_ah)} Ah. All observed events are from the June 2017 batch.</p>}
      {error && <div className="research-api-state error">Research results unavailable: {error}. Start FastAPI to load the saved evaluation records.</div>}
      {!error && !payload && <div className="research-api-state">Loading saved research results from the backend…</div>}
      {result?.status === 'unavailable' && <div className="research-api-state">{result.source}: saved metrics are unavailable. No values are substituted.</div>}
      {result?.status === 'available' && <><div className="research-data-source">{result.source} · values below are loaded from saved evaluation artifacts; see split/sample counts per row.</div>
        {chartRows.length > 0 && <div className="research-live-chart"><ResponsiveContainer width="100%" height="100%">
          {category === 'hybrid_claim' ? <BarChart data={chartRows} layout="vertical" margin={{ top: 8, right: 16, left: 18, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" horizontal={false} /><XAxis type="number" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis type="category" dataKey="model" width={280} tick={{ fill: '#8a7965', fontSize: 9 }} /><Tooltip /><Bar dataKey="mae" name="100-cycle RUL MAE · cycles" fill="#92704d" radius={[0, 4, 4, 0]} /></BarChart>
          : category === 'benchmark' ? <LineChart data={chartRows} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="landmark" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis tick={{ fill: '#8a7965', fontSize: 10 }} /><Tooltip /><Legend /><Line dataKey="cpdt" name="CPDT-RUL joint MAE" stroke="#92704d" strokeWidth={2} dot /><Line dataKey="extraTrees" name="Extra Trees MAE" stroke="#b28a56" strokeWidth={2} dot /></LineChart>
          : category === 'trajectory' ? <LineChart data={chartRows} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="landmark" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis tick={{ fill: '#8a7965', fontSize: 10 }} /><Tooltip /><Legend /><Line dataKey="tree" name="Best tree MAE" stroke="#92704d" strokeWidth={2} dot /><Line dataKey="cpdt" name="Baseline CPDT MAE" stroke="#b28a56" strokeWidth={2} dot /><Line dataKey="multiview" name="Multi-view MAE mean" stroke="#ad9473" strokeWidth={2} dot /><Line dataKey="candidate" name="Power-law Gaussian MAE" stroke="#85725e" strokeWidth={2} dot /></LineChart>
            : category === 'survival' ? <LineChart data={chartRows} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="landmark" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis domain={[0, 1]} tick={{ fill: '#8a7965', fontSize: 10 }} /><Tooltip /><Legend /><Line dataKey="multiview" name="Multi-view Uno C-index" stroke="#92704d" strokeWidth={2} dot /><Line dataKey="powerlaw" name="Power-law Uno C-index" stroke="#b28a56" strokeWidth={2} dot /></LineChart>
            : category === 'stages' ? <LineChart data={chartRows} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="landmark" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis tick={{ fill: '#8a7965', fontSize: 10 }} /><Tooltip /><Legend /><Line dataKey="base" name="Existing tabular MAE" stroke="#92704d" strokeWidth={2} dot /><Line dataKey="combined" name="Tabular + stage MAE" stroke="#b28a56" strokeWidth={2} dot /><Line dataKey="stage" name="Stage-only MAE" stroke="#ad9473" strokeWidth={2} dot /></LineChart>
          : <BarChart data={chartRows} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}><CartesianGrid stroke="#e4d9ca" vertical={false} /><XAxis dataKey="landmark" tick={{ fill: '#8a7965', fontSize: 10 }} /><YAxis domain={[0, 1]} tick={{ fill: '#8a7965', fontSize: 10 }} /><Tooltip /><Legend />{category === 'calibration' ? <><Bar dataKey="nominal" name="Nominal coverage" fill="#ad9473" /><Bar dataKey="observed" name="Held-out coverage" fill="#92704d" /></> : <><Bar dataKey="inCohort" name="In-cohort flag rate" fill="#ad9473" /><Bar dataKey="synthetic" name="Synthetic shift detected" fill="#b28a56" /></>}</BarChart>}
        </ResponsiveContainer></div>}
        <div className="table-scroll research-table-scroll"><table><thead><tr>{keys.map((key) => <th key={key}>{key.replaceAll('_', ' ')}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={`${category}-${index}`}>{keys.map((key) => { const value = row[key]; const display = typeof value === 'number' ? (key.includes('coverage') || key.includes('rate') || key.includes('percent') ? `${value.toFixed(2)}%` : Number(value.toFixed(3))) : value == null ? 'N/A' : String(value); return <td key={key}>{display}</td>; })}</tr>)}</tbody></table>{rows.length === 0 && <div className="empty-state">No saved result rows for this evaluation.</div>}</div>
        {category === 'hybrid_claim' && hybridRidge && bestHybridBaseline && <p className="chart-footnote">On the matched five-fold cell manifest, the Ridge hybrid MAE is {fmt(hybridRidge.mae, 2)} cycles versus {String(bestHybridBaseline.model)} at {fmt(bestHybridBaseline.mae, 2)} cycles ({fmt(100 * (Number(bestHybridBaseline.mae) - Number(hybridRidge.mae)) / Number(bestHybridBaseline.mae), 1)}% lower on these 43 observed-event cells). A paired cell bootstrap gives a 95% MAE-reduction range of {fmt(hybridBootstrap?.bootstrap_95pct_low_cycles, 2)} to {fmt(hybridBootstrap?.bootstrap_95pct_high_cycles, 2)} cycles, which crosses zero. The earlier 12.2% figure used a different fold assignment and is retained only as a historical report result.</p>}
        {category === 'hybrid_claim_uncertainty' && <p className="chart-footnote">Bootstrap resamples are paired by cell over the fixed observed-event cohort. The cohort has only 43 complete EOL cells, so this uncertainty range is exploratory and does not establish population-level significance.</p>}
        <p className="chart-footnote">Survival ranking, point RUL error, trajectory fit, and interval calibration are different outcomes. The available EOL event count is small; the calibration and OOD screens are exploratory.</p></>}
    </div>
  </details>;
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
    <div className="target-flow"><div><span className="eyebrow">Signal → estimate → decision</span><h3>OJAS output chain</h3></div><div className="target-flow-line"><span className="flow-node">Measured cycle signals</span><i>→</i><span className="flow-node lime">SoH / RUL / risk</span><i>→</i><span className="flow-node teal">Trust evidence</span><i>→</i><span className="flow-node amber">PREDICT · VERIFY · ABSTAIN</span></div><p>The local FastAPI service exposes model inference; stored OOF evaluation remains separate from live sample predictions.</p></div>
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

function ResearchSection() {
  return <section className="page-section research-section" id="research">
    <SectionHeading number="04" eyebrow="For a closer look" title="The evidence behind the showcase" body="Open a topic only when you want the study setup, dataset counts, model definitions, or source details." />
    <div className="research-limit-strip"><span className="warning-marker">!</span><p><strong>Current study limits:</strong> all observed MATR end-of-life cells come from one batch; anomaly labels are simulated; and the dashboard reports research results, not field-validated performance.</p></div>
    <div className="research-detail-list">
      <details className="research-accordion"><summary><span><strong>Datasets and study population</strong><small>What data were used and how the battery cohort is formed</small></span><ChevronDown size={17} /></summary><DatasetSection /></details>
      <details className="research-accordion"><summary><span><strong>How the models were developed</strong><small>Data preparation, model training, and cell-wise validation</small></span><ChevronDown size={17} /></summary><WorkflowSection /></details>
      <details className="research-accordion"><summary><span><strong>What the estimates and scores mean</strong><small>SoH, RUL, lifetime, survival risk, and evaluation measures</small></span><ChevronDown size={17} /></summary><MetricsSection /></details>
      <details className="research-accordion"><summary><span><strong>Evidence, sources, and limitations</strong><small>Trace results to project files and review interpretation limits</small></span><ChevronDown size={17} /></summary><EvidenceSection /></details>
    </div>
    <div className="section-endnote"><span>RESEARCH NOTES</span><span>Comparisons are kept within their dataset, target definition, and validation setup.</span></div>
  </section>;
}

function EvidenceSection() {
  const [open, setOpen] = useState('Target vs metric');
  const evidence = [
    { title: 'Target vs metric', text: 'SoH, RUL, lifetime, event status, and anomaly score are model targets or outputs. MAE, RMSE, R², F1, PR-AUC, and C-index evaluate those outputs; they are not additional predictions.' },
    { title: 'Censoring and event definition', text: 'MATR survival retains 81 right-censored cells. Event time is observed EOL under the project’s documented 0.88 Ah threshold. NASA and Mendeley definitions are not pooled with MATR.' },
    { title: 'Architecture evidence', text: 'The CNN-LSTM/DeepSurv layer diagram is reconstructed from executable PyTorch definitions and run configuration. Boosted-tree diagrams represent algorithm flow; actual fitted tree topologies are not available. Hybrid feature importance is not presented as SHAP.' },
    { title: 'Available examples', text: 'The Model Playground sends requests to the local FastAPI service and uses saved models with actual dataset measurements. Stored OOF scores remain separate from the final all-cell refit used for interactive inference; no field telemetry is present.' },
  ];
  return <section className="page-section evidence-section" id="evidence">
    <SectionHeading number="07" eyebrow="Evidence & limitations" title="A useful review starts with what the data cannot show" body="The interface keeps implementation status, evaluation evidence, and research limits visible alongside scores." />
    <div className="evidence-layout"><div className="panel accordion-panel">{evidence.map((item) => <div className={`evidence-item ${open === item.title ? 'open' : ''}`} key={item.title}><button onClick={() => setOpen(open === item.title ? '' : item.title)}><span>{item.title}</span>{open === item.title ? <ChevronDown size={17} /> : <ChevronRight size={17} />}</button>{open === item.title && <p>{item.text}</p>}</div>)}</div><div className="panel sources-panel"><div className="panel-heading"><div><span className="eyebrow">Source traceability</span><h3>Repository evidence map</h3></div><FileSearch size={17} /></div><div className="source-list">{data.sources.map((item, index) => <div key={item.path}><span>{String(index + 1).padStart(2, '0')}</span><div><strong>{item.label}</strong><code>{item.path}</code></div><span className="source-check">✓</span></div>)}</div><div className="snapshot-note"><span className="status-dot" /><span>Dashboard reads compact summaries generated from these files. Raw datasets and trained weights remain in the project workspace.</span></div></div></div>
    <div className="limitation-banner"><div className="warning-marker">!</div><div><strong>Research POC — not a field-validated battery-management system</strong><p>All observed MATR failures are from one batch; cross-domain performance is poor; the anomaly labels are synthetic; and uncertainty calibration is not established for the hybrid AFT output.</p></div><button onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>Return to overview <ChevronRight size={14} /></button></div>
    <div className="section-endnote"><span>07 / 07</span><span>For full provenance and run details, open the repository reports listed in the knowledge map.</span></div>
  </section>;
}

export default App;
