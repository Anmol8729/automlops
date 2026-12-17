import { useState, type DragEvent, type FormEvent } from 'react';
import {
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Loader2,
  Rocket,
  Sliders,
  UploadCloud,
  Zap,
} from 'lucide-react';
import { uploadAndTrain } from '../api/client';
import type { ActiveProject, UploadAndTrainResponse } from '../types/api';

interface OnboardingViewProps {
  activeProject: ActiveProject | null;
  onTrainingComplete: (result: UploadAndTrainResponse) => Promise<void> | void;
}

export function OnboardingView({
  activeProject,
  onTrainingComplete,
}: OnboardingViewProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [csvColumns, setCsvColumns] = useState<string[]>(() => {
    if (activeProject?.feature_columns?.length) {
      return [...activeProject.feature_columns, activeProject.target_column];
    }
    return ['Class'];
  });
  const [targetColumn, setTargetColumn] = useState<string>(
    activeProject?.target_column || 'Class'
  );
  const [rMin, setRMin] = useState<number>(activeProject?.constraints?.r_min ?? 0.75);
  const [pMin, setPMin] = useState<number>(activeProject?.constraints?.p_min ?? 0.7);
  const [lMaxMs, setLMaxMs] = useState<number>(
    activeProject?.constraints?.l_max_ms ?? 50
  );
  const [tuningMode, setTuningMode] = useState<'fast' | 'deep'>(
    activeProject?.tuning_mode === 'deep' ? 'deep' : 'fast'
  );
  const [isDragging, setIsDragging] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<UploadAndTrainResponse | null>(null);

  const inspectCsvHeader = async (file: File) => {
    setSelectedFile(file);
    setError(null);
    try {
      const slice = await file.slice(0, 8192).text();
      const firstLine = slice.split(/\r?\n/)[0]?.trim();
      if (firstLine) {
        const cols = firstLine
          .split(',')
          .map((c) => c.trim().replace(/^"|"$/g, ''))
          .filter(Boolean);
        if (cols.length > 0) {
          setCsvColumns(cols);
          if (cols.includes('Class')) {
            setTargetColumn('Class');
          } else {
            setTargetColumn(cols[cols.length - 1]);
          }
        }
      }
    } catch {
      // Keep default target column if header inspection fails
    }
  };

  const handleDrop = async (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      await inspectCsvHeader(file);
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setIsTraining(true);
    setError(null);
    setResult(null);
    try {
      const res = await uploadAndTrain({
        file: selectedFile,
        target_column: targetColumn,
        r_min: rMin,
        p_min: pMin,
        l_max_ms: lMaxMs,
        tuning_mode: tuningMode,
      });
      setResult(res);
      await onTrainingComplete(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setIsTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-white">
          Project Onboarding &amp; SLA Constraints
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Upload a labeled CSV dataset (or reuse the server-side{' '}
          <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-slate-200">
            data/creditcard.csv
          </code>
          ), define production constraints, and launch Automated Model Selection &amp; Deployment.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Dataset Upload & Target Column */}
        <div className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-6">
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
            <Database className="h-4 w-4 text-indigo-400" />
            <span>1. Dataset &amp; Target Configuration</span>
          </div>

          <label
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
              isDragging
                ? 'border-indigo-400 bg-indigo-500/10'
                : 'border-slate-700 bg-slate-950/50 hover:border-slate-500'
            }`}
          >
            <UploadCloud className="mb-3 h-10 w-10 text-indigo-400" />
            {selectedFile ? (
              <div className="space-y-1">
                <div className="flex items-center justify-center gap-2 font-medium text-emerald-400">
                  <FileSpreadsheet className="h-4 w-4" />
                  <span>{selectedFile.name}</span>
                </div>
                <p className="text-xs text-slate-400">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB &middot;{' '}
                  {csvColumns.length} columns detected
                </p>
              </div>
            ) : (
              <div className="space-y-1">
                <p className="text-sm font-medium text-slate-200">
                  Drag &amp; drop a CSV file here, or click to browse
                </p>
                <p className="text-xs text-slate-400">
                  Optional: leave empty to train on{' '}
                  <span className="font-mono text-slate-300">
                    {activeProject?.dataset_path || 'data/raw/creditcard.csv'}
                  </span>
                </p>
              </div>
            )}
            <input
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void inspectCsvHeader(f);
              }}
            />
          </label>

          {selectedFile && (
            <button
              type="button"
              onClick={() => setSelectedFile(null)}
              className="text-xs text-slate-400 underline hover:text-slate-200"
            >
              Clear selected file and reuse server dataset
            </button>
          )}

          <div>
            <label
              htmlFor="target-column-select"
              className="block text-sm font-medium text-slate-300"
            >
              Target Column
            </label>
            <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <select
                id="target-column-select"
                value={csvColumns.includes(targetColumn) ? targetColumn : '__custom__'}
                onChange={(e) => {
                  if (e.target.value !== '__custom__') {
                    setTargetColumn(e.target.value);
                  }
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                {csvColumns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                  </option>
                ))}
                {!csvColumns.includes(targetColumn) && (
                  <option value="__custom__">Custom: {targetColumn}</option>
                )}
              </select>
              <input
                type="text"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                placeholder="Target column name"
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>
        </div>

        {/* Constraints & Tuning Mode */}
        <div className="flex flex-col justify-between space-y-5 rounded-xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-6">
          <div className="space-y-5">
            <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
              <Sliders className="h-4 w-4 text-indigo-400" />
              <span>2. Hard Constraints &amp; Tuning Mode</span>
            </div>

            {/* R_min */}
            <div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-slate-300">
                  Minimum Recall (<code className="font-mono text-indigo-300">R_min</code>)
                </span>
                <span className="font-mono font-semibold text-indigo-400">
                  {rMin.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.99}
                step={0.01}
                value={rMin}
                onChange={(e) => setRMin(parseFloat(e.target.value))}
                className="mt-2 w-full"
              />
            </div>

            {/* P_min */}
            <div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-slate-300">
                  Minimum Precision (<code className="font-mono text-indigo-300">P_min</code>)
                </span>
                <span className="font-mono font-semibold text-indigo-400">
                  {pMin.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.99}
                step={0.01}
                value={pMin}
                onChange={(e) => setPMin(parseFloat(e.target.value))}
                className="mt-2 w-full"
              />
            </div>

            {/* L_max */}
            <div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-slate-300">
                  Max Single-Row Latency (<code className="font-mono text-indigo-300">L_max</code>)
                </span>
                <span className="font-mono font-semibold text-indigo-400">
                  {lMaxMs.toFixed(0)} ms
                </span>
              </div>
              <input
                type="range"
                min={5}
                max={200}
                step={1}
                value={lMaxMs}
                onChange={(e) => setLMaxMs(parseFloat(e.target.value))}
                className="mt-2 w-full"
              />
            </div>

            {/* Tuning Mode Toggle */}
            <div>
              <span className="block text-sm font-medium text-slate-300">
                Tuning Mode
              </span>
              <div className="mt-2 grid grid-cols-2 gap-3">
                <button
                  type="button"
                  onClick={() => setTuningMode('fast')}
                  className={`rounded-lg border p-3 text-left transition ${
                    tuningMode === 'fast'
                      ? 'border-indigo-500 bg-indigo-500/15 text-white'
                      : 'border-slate-700 bg-slate-950/60 text-slate-400 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Zap className="h-4 w-4 text-amber-400" />
                    <span>Fast</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    Defaults + threshold sweep (0.05–0.95)
                  </p>
                </button>
                <button
                  type="button"
                  onClick={() => setTuningMode('deep')}
                  className={`rounded-lg border p-3 text-left transition ${
                    tuningMode === 'deep'
                      ? 'border-indigo-500 bg-indigo-500/15 text-white'
                      : 'border-slate-700 bg-slate-950/60 text-slate-400 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Sliders className="h-4 w-4 text-indigo-400" />
                    <span>Deep</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    5-iter RandomizedSearchCV + sweep
                  </p>
                </button>
              </div>
            </div>
          </div>

          <button
            type="submit"
            disabled={isTraining}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isTraining ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Training &amp; Registering @champion...</span>
              </>
            ) : (
              <>
                <Rocket className="h-4 w-4" />
                <span>Train &amp; Deploy</span>
              </>
            )}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
          {error}
        </div>
      )}

      {result && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-5">
          <div className="flex items-center gap-2 text-emerald-300">
            <CheckCircle2 className="h-5 w-5" />
            <h3 className="font-semibold">Pipeline Training Completed</h3>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-4 text-sm md:grid-cols-5">
            <div>
              <span className="block text-xs text-slate-400">Dataset Rows</span>
              <span className="font-mono font-semibold text-white">
                {result.dataset_rows.toLocaleString()}
              </span>
            </div>
            <div>
              <span className="block text-xs text-slate-400">@champion Model</span>
              <span className="font-semibold text-white">{result.champion_model}</span>
            </div>
            <div>
              <span className="block text-xs text-slate-400">Gate Status</span>
              <span
                className={`inline-flex rounded px-2 py-0.5 text-xs font-semibold ${
                  result.gate_passed
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-amber-500/20 text-amber-300'
                }`}
              >
                {result.gate_passed ? 'PASSED' : 'BASELINE ACTIVE'}
              </span>
            </div>
            <div>
              <span className="block text-xs text-slate-400">X-API-Key</span>
              <span className="font-mono text-xs text-indigo-300">{result.api_key}</span>
            </div>
            <div>
              <span className="block text-xs text-slate-400">Endpoint</span>
              <span className="font-mono text-xs text-slate-200">{result.endpoint_url}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
