import { useEffect, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  FileSpreadsheet,
  KeyRound,
  Loader2,
  Play,
  SlidersHorizontal,
  Terminal,
} from 'lucide-react';
import {
  API_BASE_URL,
  downloadChampionModel,
  predictBatch,
  predictSingle,
  updateChampionThreshold,
} from '../api/client';
import type { ActiveProject, ChampionState, PredictResponse } from '../types/api';

interface LiveApiStudioViewProps {
  activeProject: ActiveProject | null;
  champion: ChampionState | null;
  onChampionUpdated: (updated: ChampionState) => void;
}

const DEFAULT_SAMPLE_FEATURES: Record<string, number> = {
  Time: 0.0,
  V1: -1.359807,
  V2: -0.072781,
  V3: 2.536347,
  V4: 1.378155,
  V5: -0.338321,
  V6: 0.462388,
  V7: 0.239599,
  V8: 0.098698,
  V9: 0.363787,
  V10: 0.090794,
  V11: -0.5516,
  V12: -0.617801,
  V13: -0.99139,
  V14: -0.311169,
  V15: 1.468177,
  V16: -0.470401,
  V17: 0.207971,
  V18: 0.025791,
  V19: 0.403993,
  V20: 0.251412,
  V21: -0.018307,
  V22: 0.277838,
  V23: -0.110474,
  V24: 0.066928,
  V25: 0.128539,
  V26: -0.189115,
  V27: 0.133558,
  V28: -0.021053,
  Amount: 149.62,
};

export function LiveApiStudioView({
  activeProject,
  champion,
  onChampionUpdated,
}: LiveApiStudioViewProps) {
  const apiKey = activeProject?.api_key || 'amlops_live_default_key_2026';

  const [featuresJson, setFeaturesJson] = useState<string>(() =>
    JSON.stringify({ features: DEFAULT_SAMPLE_FEATURES }, null, 2)
  );
  const [threshold, setThreshold] = useState<number>(
    champion?.decision_threshold ?? 0.5
  );
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState<PredictResponse | null>(
    null
  );
  const [predictError, setPredictError] = useState<string | null>(null);

  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchStatus, setBatchStatus] = useState<string | null>(null);
  const [batchPreview, setBatchPreview] = useState<string[]>([]);
  const [batchError, setBatchError] = useState<string | null>(null);

  const [savingThreshold, setSavingThreshold] = useState(false);
  const [thresholdMessage, setThresholdMessage] = useState<string | null>(null);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [downloadMessage, setDownloadMessage] = useState<string | null>(null);

  useEffect(() => {
    if (champion?.decision_threshold !== undefined) {
      setThreshold(champion.decision_threshold);
    }
  }, [champion?.decision_threshold]);

  const curlSnippet = `curl -X POST "${API_BASE_URL}/predict" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: ${apiKey}" \\
  -d '${JSON.stringify({
    features: { Time: 406.0, V1: -1.35, Amount: 149.62 },
  })}'`;

  const copyText = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const handleRunPrediction = async () => {
    setPredicting(true);
    setPredictError(null);
    try {
      const parsed = JSON.parse(featuresJson) as {
        features?: Record<string, unknown>;
      };
      const featurePayload = parsed.features ?? (parsed as Record<string, unknown>);
      const res = await predictSingle(apiKey, featurePayload);
      setPredictionResult(res);
    } catch (err) {
      setPredictError(
        err instanceof Error ? err.message : 'Prediction request failed.'
      );
    } finally {
      setPredicting(false);
    }
  };

  const handleThresholdSave = async (nextVal: number) => {
    setSavingThreshold(true);
    setThresholdMessage(null);
    try {
      const updated = await updateChampionThreshold(nextVal);
      onChampionUpdated(updated);
      setThresholdMessage(
        `Threshold updated to ${updated.decision_threshold.toFixed(2)} without retraining.`
      );
    } catch (err) {
      setThresholdMessage(
        err instanceof Error ? err.message : 'Failed to update threshold.'
      );
    } finally {
      setSavingThreshold(false);
    }
  };

  const handleBatchPredict = async () => {
    if (!batchFile) return;
    setBatchLoading(true);
    setBatchError(null);
    setBatchStatus(null);
    setBatchPreview([]);
    try {
      const { csvText, filename } = await predictBatch(apiKey, batchFile);
      const lines = csvText.trim().split(/\r?\n/);
      setBatchStatus(
        `Downloaded ${filename} (${Math.max(0, lines.length - 1)} predicted rows).`
      );
      setBatchPreview(lines.slice(0, 6));
    } catch (err) {
      setBatchError(
        err instanceof Error ? err.message : 'Batch prediction failed.'
      );
    } finally {
      setBatchLoading(false);
    }
  };

  const handleDownloadModel = async () => {
    setDownloadingModel(true);
    setDownloadMessage(null);
    try {
      const filename = await downloadChampionModel(apiKey);
      setDownloadMessage(`Downloaded ${filename}`);
    } catch (err) {
      setDownloadMessage(
        err instanceof Error ? err.message : 'Model download failed.'
      );
    } finally {
      setDownloadingModel(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-white">
          Live API &amp; Tuning Studio
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Inspect your active production endpoint, test real-time &amp; batch inference with{' '}
          <code className="font-mono text-indigo-300">X-API-Key</code>, tune the decision
          threshold live, and export the{' '}
          <code className="font-mono text-indigo-300">@champion</code> artifact.
        </p>
      </div>

      {/* API Key & Snippets */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
              <KeyRound className="h-4 w-4 text-indigo-400" />
              <span>Active Client Credentials</span>
            </div>
            <button
              type="button"
              onClick={() => void copyText('apikey', apiKey)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
            >
              {copiedId === 'apikey' ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy Key</span>
                </>
              )}
            </button>
          </div>
          <div className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-2.5 font-mono text-sm text-indigo-300">
            {apiKey}
          </div>
          <div className="text-xs text-slate-400">
            Endpoint:{' '}
            <span className="font-mono text-slate-200">{API_BASE_URL}/predict</span>
          </div>
        </div>

        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-7">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
              <Terminal className="h-4 w-4 text-indigo-400" />
              <span>Copyable cURL Request</span>
            </div>
            <button
              type="button"
              onClick={() => void copyText('curl', curlSnippet)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
            >
              {copiedId === 'curl' ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy cURL</span>
                </>
              )}
            </button>
          </div>
          <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-300">
            {curlSnippet}
          </pre>
        </div>
      </div>

      {/* Live Threshold Tuning & Model Export */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-7">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
              <SlidersHorizontal className="h-4 w-4 text-indigo-400" />
              <span>Live Decision Threshold Tuning</span>
            </div>
            <span className="rounded-md bg-indigo-500/15 px-2.5 py-1 font-mono text-sm font-semibold text-indigo-300">
              {threshold.toFixed(2)}
            </span>
          </div>

          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            onMouseUp={() => void handleThresholdSave(threshold)}
            onTouchEnd={() => void handleThresholdSave(threshold)}
            className="w-full"
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-slate-400">
              Updates <code className="font-mono text-slate-300">state/champion.json</code>{' '}
              immediately via <code className="font-mono text-slate-300">PATCH /champion/threshold</code>.
            </p>
            <button
              type="button"
              disabled={savingThreshold}
              onClick={() => void handleThresholdSave(threshold)}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {savingThreshold && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>Apply Threshold</span>
            </button>
          </div>

          {thresholdMessage && (
            <p className="text-xs text-emerald-300">{thresholdMessage}</p>
          )}
        </div>

        <div className="flex flex-col justify-between space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-5">
          <div>
            <h3 className="text-sm font-medium text-slate-200">
              Export Production Model Artifact
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Streams the live MLflow <code className="font-mono text-indigo-300">@champion</code>{' '}
              pipeline serialized as a portable <code className="font-mono">.joblib</code> file.
            </p>
          </div>
          <div className="space-y-2">
            <button
              type="button"
              disabled={downloadingModel}
              onClick={() => void handleDownloadModel()}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-indigo-500/50 bg-indigo-600/20 px-4 py-2.5 text-sm font-semibold text-indigo-200 transition hover:bg-indigo-600/30 disabled:opacity-50"
            >
              {downloadingModel ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Download className="h-4 w-4" />
              )}
              <span>Download Champion Model (.joblib)</span>
            </button>
            {downloadMessage && (
              <p className="text-xs text-emerald-300">{downloadMessage}</p>
            )}
          </div>
        </div>
      </div>

      {/* Single Prediction Tester & Batch CSV Runner */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Single Transaction Tester */}
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-7">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-medium text-slate-200">
              Interactive Single-Transaction Prediction Tester
            </h3>
            <button
              type="button"
              onClick={() =>
                void copyText('json', featuresJson)
              }
              className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
            >
              {copiedId === 'json' ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>Copy JSON</span>
            </button>
          </div>

          <textarea
            rows={11}
            value={featuresJson}
            onChange={(e) => setFeaturesJson(e.target.value)}
            className="w-full rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
          />

          <div className="flex items-center justify-between gap-4">
            <button
              type="button"
              onClick={() =>
                setFeaturesJson(
                  JSON.stringify({ features: DEFAULT_SAMPLE_FEATURES }, null, 2)
                )
              }
              className="text-xs text-slate-400 underline hover:text-slate-200"
            >
              Reset sample transaction
            </button>
            <button
              type="button"
              disabled={predicting}
              onClick={() => void handleRunPrediction()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {predicting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              <span>Run Prediction</span>
            </button>
          </div>

          {predictError && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
              {predictError}
            </div>
          )}

          {predictionResult && (
            <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className={`rounded-full px-3 py-1 text-xs font-bold ${
                    predictionResult.prediction === 1
                      ? 'bg-rose-500/20 text-rose-300'
                      : 'bg-emerald-500/20 text-emerald-300'
                  }`}
                >
                  {predictionResult.prediction === 1
                    ? 'FRAUD DETECTED (1)'
                    : 'LEGITIMATE (0)'}
                </span>
                <span className="font-mono text-xs text-slate-400">
                  {predictionResult.model_name} v{predictionResult.model_version} &middot;{' '}
                  {predictionResult.latency_ms.toFixed(2)} ms
                </span>
              </div>

              <div>
                <div className="flex justify-between text-xs text-slate-300">
                  <span>Fraud Probability</span>
                  <span className="font-mono">
                    {(predictionResult.fraud_probability * 100).toFixed(2)}% (threshold{' '}
                    {predictionResult.threshold_used.toFixed(2)})
                  </span>
                </div>
                <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all ${
                      predictionResult.prediction === 1
                        ? 'bg-rose-500'
                        : 'bg-emerald-500'
                    }`}
                    style={{
                      width: `${Math.min(100, Math.max(2, predictionResult.fraud_probability * 100))}%`,
                    }}
                  />
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Batch CSV Prediction Runner */}
        <div className="flex flex-col justify-between space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-5">
          <div className="space-y-4">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
              <FileSpreadsheet className="h-4 w-4 text-indigo-400" />
              <span>Batch CSV Prediction Runner</span>
            </div>
            <p className="text-xs text-slate-400">
              Upload an unlabeled CSV file to score all rows via{' '}
              <code className="font-mono text-slate-300">POST /predict/batch</code> and
              download the enriched CSV with{' '}
              <code className="font-mono text-slate-300">prediction</code> and{' '}
              <code className="font-mono text-slate-300">fraud_probability</code>.
            </p>

            <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center hover:border-slate-500">
              <FileSpreadsheet className="mb-2 h-7 w-7 text-slate-400" />
              <span className="text-xs font-medium text-slate-200">
                {batchFile ? batchFile.name : 'Choose unlabeled CSV file'}
              </span>
              <input
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setBatchFile(f);
                }}
              />
            </label>

            <button
              type="button"
              disabled={!batchFile || batchLoading}
              onClick={() => void handleBatchPredict()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {batchLoading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              <span>Run Batch Prediction</span>
            </button>

            {batchError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
                {batchError}
              </div>
            )}

            {batchStatus && (
              <div className="space-y-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-300">
                <p>{batchStatus}</p>
                {batchPreview.length > 0 && (
                  <pre className="max-h-40 overflow-auto rounded bg-slate-950 p-2 font-mono text-[11px] text-slate-300">
                    {batchPreview.join('\n')}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
