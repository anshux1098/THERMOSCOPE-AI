import { useCallback, useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check, Download, Flame, ShieldAlert, SkipForward } from 'lucide-react';
import { api } from '../api/client';
import type { CanonicalLabel, HotspotItem, TaxonomyResponse } from '../api/types';
import { useConsoleStore } from '../store/useConsoleStore';
import {
  Button,
  EmptyState,
  EntityRow,
  FilterChip,
  KeyValueList,
  LogList,
  Meter,
  PanelCard,
  StatusChip,
  formatDistance,
  priorityTone,
  severityTone,
} from '../components/ui/primitives';

/** Analyst Review Queue (320px queue | center persistent map + evidence | 272px action rail). */
export function ReviewQueueView({
  taxonomy,
  mapSlot,
}: {
  taxonomy?: TaxonomyResponse;
  mapSlot: React.ReactNode;
}) {
  const qc = useQueryClient();
  const apiKey = useConsoleStore((s) => s.apiKey);
  const reviewerName = useConsoleStore((s) => s.reviewerName);
  const selectedId = useConsoleStore((s) => s.selectedId);
  const selectHotspot = useConsoleStore((s) => s.selectHotspot);
  const showToast = useConsoleStore((s) => s.showToast);

  const [priorityFilter, setPriorityFilter] = useState<'all' | 'p1_urgent' | 'p2_high' | 'conflicts'>('all');
  const [search, setSearch] = useState('');
  const [chosenLabel, setChosenLabel] = useState<CanonicalLabel>('industrial_fire');
  const [notes, setNotes] = useState('');
  const [recentLog, setRecentLog] = useState<
    { id: number; dotColor: string; title: string; subline: string; time: string }[]
  >([]);

  const queueQuery = useQuery({
    queryKey: ['review-queue', apiKey],
    queryFn: () => api.reviewQueue(apiKey, 150, false),
  });

  const filteredQueue = useMemo(() => {
    const items = queueQuery.data?.items ?? [];
    return items.filter((item) => {
      if (priorityFilter === 'p1_urgent' && item.classification.risk.review_priority !== 'p1_urgent') {
        return false;
      }
      if (priorityFilter === 'p2_high' && item.classification.risk.review_priority !== 'p2_high') {
        return false;
      }
      if (priorityFilter === 'conflicts' && !item.classification.conflict) return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        const hay = `#${item.id} ${item.classification.display_name} ${item.acq_date}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [queueQuery.data, priorityFilter, search]);

  const activeItem: HotspotItem | undefined =
    filteredQueue.find((it) => it.id === selectedId) ?? filteredQueue[0];

  // Auto-select and fly map to active review item
  useEffect(() => {
    if (!activeItem) return;
    setChosenLabel(
      activeItem.classification.final_label === 'unclassified'
        ? 'industrial_fire'
        : activeItem.classification.final_label,
    );
    if (selectedId !== activeItem.id) {
      selectHotspot(activeItem.id, {
        lat: activeItem.latitude,
        lon: activeItem.longitude,
        zoom: 11.5,
      });
    }
  }, [activeItem, selectedId, selectHotspot]);

  const advanceNext = useCallback(() => {
    if (!activeItem || filteredQueue.length <= 1) return;
    const idx = filteredQueue.findIndex((x) => x.id === activeItem.id);
    const next = filteredQueue[(idx + 1) % filteredQueue.length];
    selectHotspot(next.id, { lat: next.latitude, lon: next.longitude, zoom: 11.5 });
  }, [activeItem, filteredQueue, selectHotspot]);

  const advancePrev = useCallback(() => {
    if (!activeItem || filteredQueue.length <= 1) return;
    const idx = filteredQueue.findIndex((x) => x.id === activeItem.id);
    const prev = filteredQueue[(idx - 1 + filteredQueue.length) % filteredQueue.length];
    selectHotspot(prev.id, { lat: prev.latitude, lon: prev.longitude, zoom: 11.5 });
  }, [activeItem, filteredQueue, selectHotspot]);

  const submitMutation = useMutation({
    mutationFn: (labelToSave: CanonicalLabel) => {
      if (!activeItem) throw new Error('No active detection');
      return api.submitReview(
        {
          detection_id: activeItem.id,
          reviewer: reviewerName || 'analyst',
          label: labelToSave,
          notes: notes.trim() || null,
        },
        apiKey,
      );
    },
    onSuccess: (res) => {
      const now = new Date().toTimeString().slice(0, 5);
      setRecentLog((prev) => [
        {
          id: res.review_id,
          dotColor: '#6F8756',
          title: `#${res.detection_id} → ${res.label}`,
          subline: notes.trim() || 'Gold label saved',
          time: now,
        },
        ...prev.slice(0, 14),
      ]);
      setNotes('');
      showToast(`Saved gold label '${res.label}' for #${res.detection_id}`, 'success');
      void qc.invalidateQueries({ queryKey: ['review-queue'] });
      void qc.invalidateQueries({ queryKey: ['hotspots-geojson'] });
      void qc.invalidateQueries({ queryKey: ['stats'] });
      advanceNext();
    },
    onError: (err) => {
      showToast(err instanceof Error ? err.message : 'Failed to save review', 'critical');
    },
  });

  // Keyboard triage: A approve/save, J next, K previous
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      const key = e.key.toLowerCase();
      if (key === 'j') {
        e.preventDefault();
        advanceNext();
      } else if (key === 'k') {
        e.preventDefault();
        advancePrev();
      } else if (key === 'a' && activeItem && !submitMutation.isPending) {
        e.preventDefault();
        submitMutation.mutate(chosenLabel);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [activeItem, advanceNext, advancePrev, chosenLabel, submitMutation]);

  const handleExportGold = async () => {
    try {
      const data = await api.exportReviews(apiKey);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `thermoscope_gold_reviews_${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      showToast(`Exported ${data.count} gold review(s)`, 'success');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Export failed', 'critical');
    }
  };

  return (
    <>
      {/* Left 320px Priority Queue */}
      <aside
        style={{ gridArea: 'queue' }}
        className="w-[320px] bg-surface border-r border-line flex flex-col min-h-0 overflow-hidden"
      >
        <div className="p-2.5 bg-gutter border-b border-line space-y-2 shrink-0">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-title text-ink">Analyst Review Queue</h2>
              <span className="text-micro tabular text-ink-muted">
                {filteredQueue.length} pending · sorted by priority &amp; hazard
              </span>
            </div>
            <Button size="sm" variant="secondary" onClick={() => void handleExportGold()}>
              <Download className="size-3" /> Export
            </Button>
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter by ID or class..."
            className="w-full h-7 px-2 rounded bg-raised border border-line text-body text-ink placeholder:text-ink-muted focus:outline-none focus:border-line-focus"
          />

          <div className="flex flex-wrap gap-1">
            <FilterChip
              label="All"
              active={priorityFilter === 'all'}
              onClick={() => setPriorityFilter('all')}
            />
            <FilterChip
              label="P1 Urgent"
              active={priorityFilter === 'p1_urgent'}
              onClick={() => setPriorityFilter('p1_urgent')}
            />
            <FilterChip
              label="P2 High"
              active={priorityFilter === 'p2_high'}
              onClick={() => setPriorityFilter('p2_high')}
            />
            <FilterChip
              label="Conflicts"
              active={priorityFilter === 'conflicts'}
              onClick={() => setPriorityFilter('conflicts')}
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto">
          {queueQuery.isError ? (
            <div className="p-3">
              <EmptyState
                icon={<ShieldAlert className="size-4" />}
                title="Queue unavailable"
                hint="Set your Analyst X-API-Key in Settings (top-right gear) or verify the FastAPI backend is running."
              />
            </div>
          ) : filteredQueue.length === 0 ? (
            <div className="p-3">
              <EmptyState
                icon={<Check className="size-4" />}
                title="Queue clear"
                hint="No unreviewed detections match the current priority filter."
              />
            </div>
          ) : (
            filteredQueue.map((item) => (
              <EntityRow
                key={item.id}
                id={`#${item.id}`}
                name={item.frp !== null ? `${item.frp.toFixed(1)} MW` : '—'}
                subline={`${item.classification.display_name} · Ind ${formatDistance(
                  item.spatial_context.industry?.distance_m,
                )}`}
                icon={<Flame className="size-3.5" />}
                chip={{
                  label: `${item.classification.risk.severity} · ${item.classification.risk.hazard_score.toFixed(0)}`,
                  tone: severityTone(item.classification.risk.severity),
                }}
                selected={activeItem?.id === item.id}
                onSelect={() =>
                  selectHotspot(item.id, {
                    lat: item.latitude,
                    lon: item.longitude,
                    zoom: 11.5,
                  })
                }
              />
            ))
          )}
        </div>
      </aside>

      {/* Center: Persistent Map + Evidence Assessment Card */}
      <div
        style={{ gridArea: 'center' }}
        className="flex flex-col min-w-0 min-h-0 overflow-hidden"
      >
        <div className="flex-1 min-h-0 relative">{mapSlot}</div>

        {activeItem && (
          <div className="bg-surface border-t border-line p-3 grid grid-cols-2 gap-3 shrink-0">
            <div>
              <div className="text-micro uppercase tracking-[0.06em] font-semibold text-ink-muted mb-1">
                Evidence &amp; Rule Consensus
              </div>
              <ul className="space-y-1 text-label text-ink-2">
                {activeItem.classification.explanation.map((e, idx) => (
                  <li key={idx}>• {e}</li>
                ))}
              </ul>
            </div>
            <div>
              <div className="text-micro uppercase tracking-[0.06em] font-semibold text-ink-muted mb-1">
                Risk Hazard Factors ({activeItem.classification.risk.hazard_score.toFixed(0)}/100)
              </div>
              <KeyValueList
                rows={[
                  { label: 'Priority', value: activeItem.classification.risk.review_priority },
                  {
                    label: 'Industry / Forest',
                    value: `${formatDistance(activeItem.spatial_context.industry?.distance_m)} / ${formatDistance(
                      activeItem.spatial_context.forest?.distance_m,
                    )}`,
                  },
                  {
                    label: 'Persistence',
                    value: `${activeItem.persistence.active_days_30d}d (${activeItem.persistence.count_30d} obs)`,
                  },
                ]}
              />
            </div>
          </div>
        )}
      </div>

      {/* Right 272px Action Rail */}
      <aside
        style={{ gridArea: 'rail' }}
        className="w-rail bg-canvas border-l border-line p-2 space-y-2 overflow-y-auto"
      >
        {activeItem ? (
          <>
            <PanelCard
              title="Classification & Provenance"
              action={
                <StatusChip
                  label={activeItem.classification.risk.review_priority.replace('_', ' ')}
                  tone={priorityTone(activeItem.classification.risk.review_priority)}
                />
              }
            >
              <div className="space-y-2">
                <KeyValueList
                  rows={[
                    { label: 'Current', value: activeItem.classification.display_name },
                    { label: 'Provenance', value: activeItem.classification.label_provenance },
                    {
                      label: 'Hazard',
                      value: `${activeItem.classification.risk.hazard_score.toFixed(0)} / 100`,
                    },
                  ]}
                />
                <Meter
                  pct={activeItem.classification.risk.hazard_score}
                  tone={activeItem.classification.risk.hazard_score >= 50 ? 'critical' : 'accent'}
                />
              </div>
            </PanelCard>

            <PanelCard title="Relabel (Select 1 of 7)">
              <div className="grid grid-cols-2 gap-1.5">
                {(taxonomy?.classes ?? []).map((c) => {
                  const picked = chosenLabel === c.key;
                  return (
                    <button
                      key={c.key}
                      type="button"
                      onClick={() => setChosenLabel(c.key)}
                      className={`px-2 py-1.5 rounded border text-left text-label transition-colors flex items-center gap-1.5 ${
                        picked
                          ? 'bg-selected border-accent font-semibold text-ink'
                          : 'bg-raised border-line text-ink-2 hover:bg-hover'
                      }`}
                    >
                      <span
                        className="size-2 rounded-pill shrink-0"
                        style={{ backgroundColor: c.color_hex }}
                      />
                      <span className="truncate">{c.short_label}</span>
                    </button>
                  );
                })}
              </div>
            </PanelCard>

            <PanelCard title="Analyst Notes">
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Evidence notes (e.g. confirmed refinery flare on Sentinel-2)..."
                className="w-full p-2 rounded bg-raised border border-line text-body text-ink placeholder:text-ink-muted focus:outline-none focus:border-line-focus resize-none"
              />
              <div className="mt-2 space-y-1.5">
                <Button
                  variant="primary"
                  className="w-full"
                  disabled={submitMutation.isPending}
                  onClick={() => submitMutation.mutate(chosenLabel)}
                >
                  <Check className="size-3.5" /> Approve &amp; Save Gold Label (A)
                </Button>
                <div className="grid grid-cols-2 gap-1.5">
                  <Button variant="secondary" onClick={advancePrev}>
                    Prev (K)
                  </Button>
                  <Button variant="ghost" onClick={advanceNext}>
                    <SkipForward className="size-3" /> Skip (J)
                  </Button>
                </div>
              </div>
            </PanelCard>

            <PanelCard title="Session History" flush>
              <LogList items={recentLog} emptyText="Submitted labels appear here." />
            </PanelCard>
          </>
        ) : (
          <EmptyState
            icon={<Check className="size-4" />}
            title="Nothing selected"
            hint="Pick a detection from the left queue to inspect and assign a gold label."
          />
        )}
      </aside>
    </>
  );
}
