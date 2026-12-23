import { useEffect, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from './api/client';
import { useConsoleStore } from './store/useConsoleStore';
import { TopBar } from './components/shell/TopBar';
import { CommandSearch } from './components/shell/CommandSearch';
import { SettingsPopover } from './components/shell/SettingsPopover';
import { ThermalMap } from './components/map/ThermalMap';
import { TimelineBar } from './components/map/TimelineBar';
import { SyncedCharts } from './components/map/SyncedCharts';
import { buildTimeSlots } from './components/map/timeBuckets';
import { ToastOverlay } from './components/ui/primitives';
import { MapRightRail } from './views/MapRightRail';
import { KeyDetectionsColumn } from './views/KeyDetectionsColumn';
import { ReviewQueueView } from './views/ReviewQueueView';
import { AnalyticsView } from './views/AnalyticsView';
import { BenchmarksView } from './views/BenchmarksView';
import { ExplorerView } from './views/ExplorerView';

export default function App() {
  const activeMode = useConsoleStore((s) => s.activeMode);
  const selectedId = useConsoleStore((s) => s.selectedId);
  const filterLabels = useConsoleStore((s) => s.filterLabels);
  const setPlayheadIndex = useConsoleStore((s) => s.setPlayheadIndex);
  const toast = useConsoleStore((s) => s.toast);
  const clearToast = useConsoleStore((s) => s.clearToast);

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: api.health,
    refetchInterval: 30_000,
  });

  const taxonomyQuery = useQuery({
    queryKey: ['taxonomy'],
    queryFn: api.taxonomy,
    staleTime: Infinity,
  });

  const statsQuery = useQuery({
    queryKey: ['stats'],
    queryFn: api.stats,
    refetchInterval: 60_000,
  });

  const benchmarksQuery = useQuery({
    queryKey: ['benchmarks'],
    queryFn: api.benchmarks,
    staleTime: 60_000,
  });

  const geojsonQuery = useQuery({
    queryKey: ['hotspots-geojson', filterLabels],
    queryFn: () =>
      api.hotspotsGeoJSON({
        labels: filterLabels.length ? filterLabels : undefined,
      }),
  });

  const detailQuery = useQuery({
    queryKey: ['hotspot-detail', selectedId],
    queryFn: () => api.hotspotDetail(selectedId!),
    enabled: selectedId !== null,
  });

  const features = useMemo(() => geojsonQuery.data?.features ?? [], [geojsonQuery.data]);
  const timeSlots = useMemo(() => buildTimeSlots(features), [features]);

  // Default playhead to latest acquisition window so full dataset shows initially
  useEffect(() => {
    if (timeSlots.length > 0) {
      setPlayheadIndex(timeSlots.length - 1);
    }
  }, [timeSlots.length, setPlayheadIndex]);

  // Auto-dismiss dark toast after 4s (PDF Section 9)
  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(clearToast, 4000);
    return () => window.clearTimeout(t);
  }, [toast, clearToast]);

  const shellClass =
    activeMode === 'map'
      ? 'console-shell-map'
      : activeMode === 'review'
        ? 'console-shell-review'
        : 'console-shell-full';

  const reviewBadgeCount =
    (statsQuery.data?.by_priority?.p1_urgent ?? 0) +
    (statsQuery.data?.by_priority?.p2_high ?? 0);

  return (
    <div className={`${shellClass} bg-canvas text-ink`}>
      <TopBar
        stats={statsQuery.data}
        health={healthQuery.data}
        reviewCount={reviewBadgeCount}
      />

      {activeMode === 'map' && (
        <>
          <div style={{ gridArea: 'map' }} className="relative min-w-0 min-h-0">
            <ThermalMap features={features} timeSlots={timeSlots} />
          </div>
          <TimelineBar slots={timeSlots} />
          <SyncedCharts slots={timeSlots} />
          <KeyDetectionsColumn features={features} timeSlots={timeSlots} />
          <MapRightRail detail={detailQuery.data} taxonomy={taxonomyQuery.data} />
        </>
      )}

      {activeMode === 'review' && (
        <ReviewQueueView
          taxonomy={taxonomyQuery.data}
          mapSlot={<ThermalMap features={features} timeSlots={timeSlots} compactHud />}
        />
      )}

      {activeMode === 'analytics' && (
        <AnalyticsView stats={statsQuery.data} taxonomy={taxonomyQuery.data} />
      )}

      {activeMode === 'benchmarks' && (
        <BenchmarksView benchmarks={benchmarksQuery.data} taxonomy={taxonomyQuery.data} />
      )}

      {activeMode === 'explorer' && <ExplorerView taxonomy={taxonomyQuery.data} />}

      <CommandSearch />
      <SettingsPopover />

      {toast && (
        <ToastOverlay message={toast.message} tone={toast.tone} onClose={clearToast} />
      )}
    </div>
  );
}
