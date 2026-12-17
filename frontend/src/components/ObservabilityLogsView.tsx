import {
  Activity,
  CheckCircle2,
  Clock,
  ExternalLink,
  RefreshCw,
  Server,
  XCircle,
} from 'lucide-react';
import type { ControllerEvent, HealthResponse } from '../types/api';

interface ObservabilityLogsViewProps {
  health: HealthResponse | null;
  logs: ControllerEvent[];
  loading: boolean;
  onRefresh: () => void;
}

function EventBadge({ type }: { type: string }) {
  const upper = type.toUpperCase();
  const cls =
    upper === 'ROLLBACK'
      ? 'bg-rose-500/20 text-rose-300 border-rose-500/30'
      : upper === 'RETRAIN'
      ? 'bg-amber-500/20 text-amber-300 border-amber-500/30'
      : upper === 'GATE'
      ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30'
      : upper === 'THRESHOLD_UPDATE'
      ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30'
      : 'bg-slate-700/60 text-slate-300 border-slate-600';

  return (
    <span className={`inline-flex rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${cls}`}>
      {upper}
    </span>
  );
}

export function ObservabilityLogsView({
  health,
  logs,
  loading,
  onRefresh,
}: ObservabilityLogsViewProps) {
  const orderedLogs = [...logs].reverse();

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-white">
            Observability &amp; Self-Healing Audit Log
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Real-time service health from{' '}
            <code className="font-mono text-indigo-300">GET /health</code>, Grafana
            telemetry dashboards, and controller audit events.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>

          <a
            href="http://localhost:3001"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 hover:bg-indigo-500"
          >
            <span>Open Grafana</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* Live Health Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>FastAPI Service</span>
            <Server className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-3 flex items-center gap-2">
            {health?.status === 'ok' ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-400" />
            ) : (
              <XCircle className="h-5 w-5 text-rose-400" />
            )}
            <span className="text-lg font-bold text-white">
              {health?.status === 'ok' ? 'Healthy' : 'Unavailable'}
            </span>
          </div>
          <p className="mt-1 font-mono text-xs text-slate-400">
            {health?.service || 'automlops-pipeline'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>MLflow Registry</span>
            <Activity className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-3 flex items-center gap-2">
            {health?.mlflow_connected ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-400" />
            ) : (
              <XCircle className="h-5 w-5 text-rose-400" />
            )}
            <span className="text-lg font-bold text-white">
              {health?.mlflow_connected ? 'Connected' : 'Disconnected'}
            </span>
          </div>
          <a
            href="http://localhost:5000"
            target="_blank"
            rel="noreferrer"
            className="mt-1 inline-flex items-center gap-1 font-mono text-xs text-indigo-300 hover:underline"
          >
            <span>localhost:5000</span>
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>@champion Loaded</span>
            <Activity className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-3 flex items-center gap-2">
            {health?.champion_loaded ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-400" />
            ) : (
              <XCircle className="h-5 w-5 text-amber-400" />
            )}
            <span className="text-lg font-bold text-white">
              {health?.champion_loaded ? 'Loaded' : 'Not Loaded'}
            </span>
          </div>
          <p className="mt-1 font-mono text-xs text-slate-400">
            Version: {health?.champion_version ?? 'none'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Telemetry Stack</span>
            <ExternalLink className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-3 space-y-1.5 text-sm">
            <a
              href="http://localhost:3001"
              target="_blank"
              rel="noreferrer"
              className="flex items-center justify-between rounded bg-slate-950 px-2.5 py-1 text-xs text-indigo-300 hover:bg-slate-800"
            >
              <span>Grafana Dashboards</span>
              <span>:3001</span>
            </a>
            <a
              href="http://localhost:9090"
              target="_blank"
              rel="noreferrer"
              className="flex items-center justify-between rounded bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
            >
              <span>Prometheus Metrics</span>
              <span>:9090</span>
            </a>
          </div>
        </div>
      </div>

      {/* Audit Timeline */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
            <Clock className="h-4 w-4 text-indigo-400" />
            <span>Controller &amp; Gate Audit Timeline</span>
          </div>
          <span className="font-mono text-xs text-slate-400">
            {orderedLogs.length} events
          </span>
        </div>

        {orderedLogs.length === 0 ? (
          <p className="py-6 text-center text-sm text-slate-400">
            No controller or gate events logged yet.
          </p>
        ) : (
          <div className="space-y-3">
            {orderedLogs.map((evt, idx) => (
              <div
                key={`${evt.timestamp}-${idx}`}
                className="flex flex-col gap-2 rounded-lg border border-slate-800 bg-slate-950/70 p-4 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <EventBadge type={evt.event_type} />
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      ACTION: {evt.action}
                    </span>
                    <span
                      className={`font-mono text-[11px] ${
                        evt.quality_ok ? 'text-emerald-400' : 'text-amber-400'
                      }`}
                    >
                      quality_ok={String(evt.quality_ok)}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      drift_score={evt.drift_score.toFixed(3)}
                    </span>
                  </div>
                  <p className="text-sm text-slate-200">{evt.message}</p>
                </div>
                <span className="shrink-0 font-mono text-xs text-slate-500">
                  {evt.timestamp}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
