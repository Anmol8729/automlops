export interface HealthResponse {
  status: string;
  service: string;
  mlflow_connected: boolean;
  champion_loaded: boolean;
  champion_version: string | null;
}

export interface ProjectConstraints {
  r_min: number;
  p_min: number;
  l_max_ms: number;
}

export interface ActiveProject {
  project_name: string;
  dataset_path: string;
  target_column: string;
  feature_columns: string[];
  constraints: ProjectConstraints;
  tuning_mode: 'fast' | 'deep' | string;
  api_key: string;
}

export interface UploadAndTrainResponse {
  status: string;
  dataset_rows: number;
  champion_model: string;
  gate_passed: boolean;
  api_key: string;
  endpoint_url: string;
}

export interface PredictResponse {
  prediction: number;
  fraud_probability: number;
  threshold_used: number;
  model_name: string;
  model_version: string;
  latency_ms: number;
}

export interface ChampionMetrics {
  pr_auc: number;
  recall: number;
  precision: number;
  latency_ms: number;
}

export interface ChampionState {
  model_name: string;
  mlflow_run_id: string;
  mlflow_version: string;
  alias: string;
  decision_threshold: number;
  metrics: ChampionMetrics;
  promoted_at: string;
}

export interface CandidateModelScore {
  model: string;
  pr_auc: number;
  recall: number;
  precision: number;
  latency_ms: number;
  shift_penalty: number;
  final_score: number;
  status: string;
  reason: string;
}

export interface LeaderboardResponse {
  run_timestamp: string;
  constraints: ProjectConstraints;
  candidates: CandidateModelScore[];
}

export interface GateChecks {
  non_regression: boolean;
  hard_constraints: boolean;
  shifted_slice: boolean;
}

export interface GateLatestResponse {
  passed: boolean;
  checks: GateChecks;
  details: string;
}

export interface ControllerEvent {
  timestamp: string;
  event_type: string;
  drift_score: number;
  quality_ok: boolean;
  action: string;
  message: string;
}
