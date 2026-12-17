import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Award,
  Cpu,
  Terminal,
  UploadCloud,
} from 'lucide-react';
import {
  fetchActiveProject,
  fetchChampionState,
  fetchControllerLogs,
  fetchGateLatest,
  fetchHealth,
  fetchLeaderboard,
} from './api/client';
import { LeaderboardGateView } from './components/LeaderboardGateView';
import { LiveApiStudioView } from './components/LiveApiStudioView';
import { ObservabilityLogsView } from './components/ObservabilityLogsView';
import { OnboardingView } from './components/OnboardingView';
import type {
  ActiveProject,
  ChampionState,
  ControllerEvent,
  GateLatestResponse,
  HealthResponse,
  LeaderboardResponse,
  UploadAndTrainResponse,
} from './types/api';

type TabId = 'onboarding' | 'studio' | 'leaderboard' | 'observability';

const TABS: { id: TabId; label: string; icon: typeof UploadCloud }[] = [
  { id: 'onboarding', label: 'Onboarding & Rules', icon: UploadCloud },
  { id: 'studio', label: 'Live API & Tuning Studio', icon: Terminal },
  { id: 'leaderboard', label: 'ARS Leaderboard & Gate', icon: Award },
  { id: 'observability', label: 'Observability & Audit Log', icon: Activity },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('onboarding');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [activeProject, setActiveProject] = useState<ActiveProject | null>(null);
  const [champion, setChampion] = useState<ChampionState | null>(null);
  const [leaderboard, setLeaderboard] = useState<LeaderboardResponse | null>(null);
  const [gate, setGate] = useState<GateLatestResponse | null>(null);
  const [logs, setLogs] = useState<ControllerEvent[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setRefreshing(true);
    setBannerError(null);
    try {
      const [h, proj, champ, lb, g, evts] = await Promise.all([
        fetchHealth(),
        fetchActiveProject(),
        fetchChampionState(),
        fetchLeaderboard(),
        fetchGateLatest(),
        fetchControllerLogs(),
      ]);
      setHealth(h);
      setActiveProject(proj);
      setChampion(champ);
      setLeaderboard(lb);
      setGate(g);
      setLogs(evts);
    } catch (err) {
      setBannerError(
        err instanceof Error
          ? `Backend connection warning: ${err.message}`
          : 'Unable to reach FastAPI backend at http://localhost:8000.'
      );
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleTrainingComplete = async (_res: UploadAndTrainResponse) => {
    await loadAll();
  };

  const handleChampionUpdated = (updated: ChampionState) => {
    setChampion(updated);
    void fetchControllerLogs().then(setLogs).catch(() => undefined);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 shadow-lg shadow-indigo-500/25">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                AutoMLOps
              </h1>
              <p className="text-xs text-slate-400">
                Autonomous Training, Validation Gate &amp; Self-Healing Serving
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-3 py-1.5">
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === 'ok' ? 'bg-emerald-400' : 'bg-rose-400'
                }`}
              />
              <span className="text-slate-300">
                API {health?.status === 'ok' ? 'Online' : 'Offline'}
              </span>
            </div>

            <div className="rounded-full border border-slate-800 bg-slate-900 px-3 py-1.5 font-mono text-indigo-300">
              {champion
                ? `@champion: ${champion.model_name} v${champion.mlflow_version}`
                : '@champion: none'}
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <nav className="-mb-px flex space-x-1 overflow-x-auto">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex shrink-0 items-center gap-2 border-b-2 px-4 py-3 text-sm font-medium transition ${
                    isActive
                      ? 'border-indigo-500 text-indigo-300'
                      : 'border-transparent text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
        {bannerError && (
          <div className="mb-6 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200">
            {bannerError}
          </div>
        )}

        {activeTab === 'onboarding' && (
          <OnboardingView
            activeProject={activeProject}
            onTrainingComplete={handleTrainingComplete}
          />
        )}

        {activeTab === 'studio' && (
          <LiveApiStudioView
            activeProject={activeProject}
            champion={champion}
            onChampionUpdated={handleChampionUpdated}
          />
        )}

        {activeTab === 'leaderboard' && (
          <LeaderboardGateView
            champion={champion}
            leaderboard={leaderboard}
            gate={gate}
            loading={refreshing}
            onRefresh={() => void loadAll()}
          />
        )}

        {activeTab === 'observability' && (
          <ObservabilityLogsView
            health={health}
            logs={logs}
            loading={refreshing}
            onRefresh={() => void loadAll()}
          />
        )}
      </main>
    </div>
  );
}

export default App;
