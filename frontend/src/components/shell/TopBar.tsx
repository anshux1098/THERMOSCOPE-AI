import {
  BarChart3,
  Calendar,
  CheckSquare,
  Flame,
  Gauge,
  Map as MapIcon,
  Search,
  Settings,
  Table2,
} from 'lucide-react';
import { ConsoleMode, useConsoleStore } from '../../store/useConsoleStore';
import type { HealthResponse, StatsResponse } from '../../api/types';

const MODES: { key: ConsoleMode; label: string; icon: typeof MapIcon }[] = [
  { key: 'map', label: 'Map', icon: MapIcon },
  { key: 'review', label: 'Review', icon: CheckSquare },
  { key: 'analytics', label: 'Analytics', icon: BarChart3 },
  { key: 'benchmarks', label: 'Benchmarks', icon: Gauge },
  { key: 'explorer', label: 'Explorer', icon: Table2 },
];

export function TopBar({
  stats,
  health,
  reviewCount,
}: {
  stats?: StatsResponse;
  health?: HealthResponse;
  reviewCount: number;
}) {
  const activeMode = useConsoleStore((s) => s.activeMode);
  const setMode = useConsoleStore((s) => s.setMode);
  const setCommandOpen = useConsoleStore((s) => s.setCommandOpen);
  const settingsOpen = useConsoleStore((s) => s.settingsOpen);
  const setSettingsOpen = useConsoleStore((s) => s.setSettingsOpen);

  const minDate = stats?.db_summary.detections.min_date;
  const maxDate = stats?.db_summary.detections.max_date;
  const dateLabel = minDate && maxDate ? `${minDate} – ${maxDate}` : 'No date range';

  return (
    <header
      style={{ gridArea: 'top' }}
      className="h-topbar bg-topbar border-b border-line px-3 flex items-center justify-between gap-3 select-none z-20"
    >
      {/* Left: Brand + context + date range */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <span className="grid size-6 place-items-center rounded bg-accent text-ink-inverse">
            <Flame className="size-3.5" />
          </span>
          <span className="text-brand text-ink tracking-[-0.01em]">THERMOSCOPE-AI</span>
        </div>

        <span className="h-4 w-px bg-line shrink-0" />

        <span className="text-label font-semibold text-ink truncate hidden sm:inline">
          India Thermal Ops
        </span>

        <span className="hidden md:inline-flex items-center gap-1.5 text-label text-ink-2 tabular px-2 py-0.5 rounded bg-surface border border-line">
          <Calendar className="size-3 text-ink-muted" />
          <span>{dateLabel}</span>
        </span>
      </div>

      {/* Center: 5 Segmented Mode Tabs on gutter track */}
      <nav
        aria-label="Console modes"
        className="flex items-center gap-0.5 p-0.5 rounded bg-gutter border border-line"
      >
        {MODES.map((m) => {
          const Icon = m.icon;
          const active = activeMode === m.key;
          return (
            <button
              key={m.key}
              type="button"
              onClick={() => setMode(m.key)}
              aria-current={active ? 'page' : undefined}
              className={`inline-flex items-center gap-1.5 h-6 px-2.5 rounded text-label font-medium transition-colors ${
                active
                  ? 'bg-raised text-ink border border-line'
                  : 'bg-transparent text-ink-2 hover:text-ink hover:bg-hover border border-transparent'
              }`}
            >
              <Icon className="size-3" />
              <span>{m.label}</span>
              {m.key === 'review' && reviewCount > 0 && (
                <span className="inline-flex items-center justify-center min-w-[16px] h-4 px-1 rounded-pill bg-accent text-ink-inverse text-micro font-semibold tabular">
                  {reviewCount > 99 ? '99+' : reviewCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Right: Command search + API health + settings */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={() => setCommandOpen(true)}
          className="inline-flex items-center gap-1.5 h-6 px-2 rounded bg-surface hover:bg-hover border border-line text-label text-ink-2"
          title="Search place or detection ID (Ctrl+K)"
        >
          <Search className="size-3 text-ink-muted" />
          <span className="hidden lg:inline">Search</span>
          <kbd className="text-micro text-ink-muted font-mono">⌘K</kbd>
        </button>

        <span
          className="hidden xl:inline-flex items-center gap-1.5 text-micro tabular text-ink-2 px-2 py-0.5 rounded bg-surface border border-line"
          title={
            health
              ? `Spatial: ${health.spatial_backend} · Sites: ${health.sites_loaded}`
              : 'Connecting to FastAPI backend'
          }
        >
          <span
            className={`size-1.5 rounded-pill ${
              health?.status === 'ok' ? 'bg-success' : 'bg-warning'
            }`}
          />
          <span>
            {health?.status === 'ok'
              ? `${health.detections_loaded} det · ${health.model_loaded ?? 'rules'}`
              : 'API offline'}
          </span>
        </span>

        <button
          type="button"
          onClick={() => setSettingsOpen(!settingsOpen)}
          aria-label="Console settings and API credentials"
          className={`grid size-6 place-items-center rounded border transition-colors ${
            settingsOpen
              ? 'bg-raised border-accent text-accent'
              : 'bg-surface border-line text-ink-2 hover:bg-hover hover:text-ink'
          }`}
        >
          <Settings className="size-3.5" />
        </button>
      </div>
    </header>
  );
}
