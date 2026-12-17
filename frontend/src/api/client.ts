import type {
  ActiveProject,
  ChampionState,
  ControllerEvent,
  GateLatestResponse,
  HealthResponse,
  LeaderboardResponse,
  PredictResponse,
  UploadAndTrainResponse,
} from '../types/api';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') {
      return data.detail;
    }
    if (Array.isArray(data?.detail)) {
      return data.detail.map((item: { msg?: string }) => item.msg || JSON.stringify(item)).join('; ');
    }
    return JSON.stringify(data);
  } catch {
    return `HTTP ${res.status} ${res.statusText}`;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, init);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health');
}

export function fetchActiveProject(): Promise<ActiveProject> {
  return requestJson<ActiveProject>('/projects/active');
}

export async function fetchChampionState(): Promise<ChampionState | null> {
  const res = await fetch(`${API_BASE_URL}/champion`);
  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json() as Promise<ChampionState>;
}

export interface UploadAndTrainPayload {
  file: File | null;
  target_column: string;
  r_min: number;
  p_min: number;
  l_max_ms: number;
  tuning_mode: 'fast' | 'deep';
}

export function uploadAndTrain(
  payload: UploadAndTrainPayload
): Promise<UploadAndTrainResponse> {
  const formData = new FormData();
  if (payload.file) {
    formData.append('file', payload.file);
  }
  formData.append('target_column', payload.target_column);
  formData.append('r_min', String(payload.r_min));
  formData.append('p_min', String(payload.p_min));
  formData.append('l_max_ms', String(payload.l_max_ms));
  formData.append('tuning_mode', payload.tuning_mode);

  return requestJson<UploadAndTrainResponse>('/projects/upload-and-train', {
    method: 'POST',
    body: formData,
  });
}

export function predictSingle(
  apiKey: string,
  features: Record<string, unknown>
): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-API-Key': apiKey,
    },
    body: JSON.stringify({ features }),
  });
}

export async function predictBatch(
  apiKey: string,
  file: File
): Promise<{ csvText: string; filename: string }> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE_URL}/predict/batch`, {
    method: 'POST',
    headers: {
      'X-API-Key': apiKey,
    },
    body: formData,
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }

  const disposition = res.headers.get('Content-Disposition') || '';
  const match = disposition.match(/filename="?([^"]+)"?/i);
  const filename = match?.[1] || 'predictions.csv';
  const csvText = await res.text();

  const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);

  return { csvText, filename };
}

export function updateChampionThreshold(
  decisionThreshold: number
): Promise<ChampionState> {
  return requestJson<ChampionState>('/champion/threshold', {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ decision_threshold: decisionThreshold }),
  });
}

export async function downloadChampionModel(apiKey: string): Promise<string> {
  const res = await fetch(`${API_BASE_URL}/champion/download`, {
    method: 'GET',
    headers: {
      'X-API-Key': apiKey,
    },
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }

  const disposition = res.headers.get('Content-Disposition') || '';
  const match = disposition.match(/filename="?([^"]+)"?/i);
  const filename = match?.[1] || 'automlops_champion.joblib';
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);

  return filename;
}

export function fetchLeaderboard(): Promise<LeaderboardResponse> {
  return requestJson<LeaderboardResponse>('/ars/leaderboard');
}

export function fetchGateLatest(): Promise<GateLatestResponse> {
  return requestJson<GateLatestResponse>('/gate/latest');
}

export function fetchControllerLogs(): Promise<ControllerEvent[]> {
  return requestJson<ControllerEvent[]>('/controller/logs');
}
