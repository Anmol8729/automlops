import { Award, CheckCircle2, RefreshCw, ShieldCheck, XCircle } from 'lucide-react';
import type {
  ChampionState,
  GateLatestResponse,
  LeaderboardResponse,
} from '../types/api';

interface LeaderboardGateViewProps {
  champion: ChampionState | null;
  leaderboard: LeaderboardResponse | null;
  gate: GateLatestResponse | null;
  loading: boolean;
  onRefresh: () => void;
}

function StatusBadge({ status }: { status: string }) {
  const upper = status.toUpperCase();
  const styles =
    upper === 'PROMOTED'
      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30'
      : upper === 'BASELINE_ACTIVE'
      ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30'
      : upper === 'BLOCKED'
      ? 'bg-amber-500/20 text-amber-300 border-amber-500/30'
      : 'bg-rose-500/20 text-rose-300 border-rose-500/30';

  return (
    <span className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-semibold ${styles}`}>
      {upper}
    </span>
  );
}

function ConstraintBadge({
  label,
  passed,
}: {
  label: string;
  passed: boolean;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium ${
        passed
          ? 'bg-emerald-500/15 text-emerald-300'
          : 'bg-rose-500/15 text-rose-300'
      }`}
    >
      {passed ? (
        <CheckCircle2 className="h-3 w-3" />
      ) : (
        <XCircle className="h-3 w-3" />
      )}
      <span>{label}</span>
    </span>
  );
}

export function LeaderboardGateView({
  champion,
  leaderboard,
  gate,
  loading,
  onRefresh,
}: LeaderboardGateViewProps) {
  const constraints = leaderboard?.constraints ?? {
    r_min: 0.75,
    p_min: 0.7,
    l_max_ms: 50,
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-white">
            ARS Leaderboard &amp; Validation Gate
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Candidate ranking with hard SLA constraints, shift-penalized score, and
            non-regression Validation Gate checks.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </div>

      {/* Winning @champion Banner */}
      <div className="rounded-xl border border-indigo-500/30 bg-gradient-to-r from-indigo-950/60 via-slate-900 to-slate-900 p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-300">
              <Award className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
                  Active @champion
                </span>
                {champion && (
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                    v{champion.mlflow_version}
                  </span>
                )}
              </div>
              <h3 className="text-lg font-bold text-white">
                {champion ? champion.model_name : 'No @champion deployed yet'}
              </h3>
            </div>
          </div>

          {champion && (
            <div className="grid grid-cols-2 gap-6 text-sm sm:grid-cols-5">
              <div>
                <span className="block text-xs text-slate-400">PR-AUC</span>
                <span className="font-mono font-semibold text-white">
                  {champion.metrics.pr_auc.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="block text-xs text-slate-400">Recall</span>
                <span className="font-mono font-semibold text-white">
                  {champion.metrics.recall.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="block text-xs text-slate-400">Precision</span>
                <span className="font-mono font-semibold text-white">
                  {champion.metrics.precision.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="block text-xs text-slate-400">Latency</span>
                <span className="font-mono font-semibold text-white">
                  {champion.metrics.latency_ms.toFixed(2)} ms
                </span>
              </div>
              <div>
                <span className="block text-xs text-slate-400">Threshold</span>
                <span className="font-mono font-semibold text-indigo-300">
                  {champion.decision_threshold.toFixed(2)}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Candidate Table */}
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-6 py-4">
          <span className="text-sm font-medium text-slate-200">
            Candidate Evaluation Matrix
          </span>
          <span className="font-mono text-xs text-slate-400">
            Constraints: R &ge; {constraints.r_min} &middot; P &ge; {constraints.p_min}{' '}
            &middot; L &le; {constraints.l_max_ms} ms
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-6 py-3">Model</th>
                <th className="px-4 py-3">PR-AUC</th>
                <th className="px-4 py-3">Recall</th>
                <th className="px-4 py-3">Precision</th>
                <th className="px-4 py-3">Latency</th>
                <th className="px-4 py-3">Final Score</th>
                <th className="px-4 py-3">Constraints</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {!leaderboard?.candidates?.length ? (
                <tr>
                  <td colSpan={8} className="px-6 py-8 text-center text-slate-400">
                    No candidate evaluations recorded yet. Run{' '}
                    <span className="font-semibold text-slate-200">Train &amp; Deploy</span>{' '}
                    to generate ARS leaderboard metrics.
                  </td>
                </tr>
              ) : (
                leaderboard.candidates.map((c) => {
                  const rOk = c.recall >= constraints.r_min;
                  const pOk = c.precision >= constraints.p_min;
                  const lOk = c.latency_ms <= constraints.l_max_ms;
                  return (
                    <tr key={c.model} className="hover:bg-slate-800/30">
                      <td className="px-6 py-4">
                        <div className="font-semibold text-white">{c.model}</div>
                        <div className="text-xs text-slate-400">{c.reason}</div>
                      </td>
                      <td className="px-4 py-4 font-mono text-slate-200">
                        {c.pr_auc.toFixed(4)}
                      </td>
                      <td className="px-4 py-4 font-mono text-slate-200">
                        {c.recall.toFixed(4)}
                      </td>
                      <td className="px-4 py-4 font-mono text-slate-200">
                        {c.precision.toFixed(4)}
                      </td>
                      <td className="px-4 py-4 font-mono text-slate-200">
                        {c.latency_ms.toFixed(2)} ms
                      </td>
                      <td className="px-4 py-4 font-mono font-semibold text-indigo-300">
                        {c.final_score.toFixed(4)}
                      </td>
                      <td className="px-4 py-4">
                        <div className="flex flex-wrap gap-1.5">
                          <ConstraintBadge label="R" passed={rOk} />
                          <ConstraintBadge label="P" passed={pOk} />
                          <ConstraintBadge label="L" passed={lOk} />
                        </div>
                      </td>
                      <td className="px-4 py-4">
                        <StatusBadge status={c.status} />
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Validation Gate Checks */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
            <ShieldCheck className="h-4 w-4 text-indigo-400" />
            <span>Validation Gate Results</span>
          </div>
          {gate && (
            <span
              className={`rounded-full px-3 py-1 text-xs font-bold ${
                gate.passed
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-amber-500/20 text-amber-300'
              }`}
            >
              {gate.passed ? 'GATE PASSED' : 'GATE FAILED / CONSTRAINT GAP'}
            </span>
          )}
        </div>

        {gate ? (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              {[
                { key: 'Non-Regression Check', ok: gate.checks.non_regression },
                { key: 'Hard Constraints Check', ok: gate.checks.hard_constraints },
                { key: 'Shifted Slice Robustness', ok: gate.checks.shifted_slice },
              ].map((item) => (
                <div
                  key={item.key}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-4 py-3"
                >
                  <span className="text-sm text-slate-300">{item.key}</span>
                  {item.ok ? (
                    <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-400">
                      <CheckCircle2 className="h-4 w-4" />
                      PASS
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-xs font-semibold text-rose-400">
                      <XCircle className="h-4 w-4" />
                      FAIL
                    </span>
                  )}
                </div>
              ))}
            </div>
            <p className="font-mono text-xs text-slate-400">{gate.details}</p>
          </div>
        ) : (
          <p className="mt-3 text-sm text-slate-400">
            No Validation Gate results available yet.
          </p>
        )}
      </div>
    </div>
  );
}
