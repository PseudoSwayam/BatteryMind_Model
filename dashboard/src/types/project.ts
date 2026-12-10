export type MetricRow = Record<string, any>;

export interface DatasetCard {
  id: string;
  name: string;
  family: string;
  origin: string;
  rawCells: number | null;
  canonicalCells: number | null;
  rawCycleRecords: number | null;
  processedRows: number | null;
  validCycles: number | null;
  events: number | null;
  censored: number | null;
  features: number | null;
  targets: string[];
  status: string;
  note: string;
  source: string;
  schema: string[][];
}

export interface ProjectSnapshot {
  project: {
    name: string;
    subtitle: string;
    description: string;
    cohort: string;
    hardware: string;
    stats: { label: string; value: string; detail: string }[];
  };
  datasets: DatasetCard[];
  nasaScores: MetricRow[];
  matrSohScores: MetricRow[];
  matrRulScores: MetricRow[];
  earlyLifeScores: MetricRow[];
  hybridScores: MetricRow[];
  crossDatasetScores: MetricRow[];
  anomalyScores: MetricRow[];
  sensorTrustScores: MetricRow[];
  legacyModelStatus: MetricRow[];
  shap: MetricRow[];
  trainingSeries: MetricRow[];
  deepSurvSummary: MetricRow;
  physicsHybridMetadata: MetricRow;
  survivalTargetCounts: { cells: number; events: number; censored: number };
  pointExample: MetricRow;
  catboostExample: MetricRow;
  sohExample: MetricRow;
  aftExample: MetricRow;
  survivalExample: MetricRow;
  sources: { label: string; path: string }[];
}

export interface ArchitectureNode {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  sub: string;
  detail: string;
  tone?: 'input' | 'conv' | 'sequence' | 'head' | 'output' | 'neutral';
}

export interface ArchitectureLink {
  from: string;
  to: string;
  label?: string;
  dashed?: boolean;
}

export interface ArchitectureSpec {
  width: number;
  height: number;
  nodes: ArchitectureNode[];
  links: ArchitectureLink[];
}

export interface ModelSpec {
  id: string;
  name: string;
  category: 'Baseline' | 'Developed' | 'System';
  status: string;
  objective: string;
  inputs: string[];
  outputs: string[];
  training: string;
  source: string[];
  limitation: string;
  architecture: ArchitectureSpec;
  example?: MetricRow;
}
