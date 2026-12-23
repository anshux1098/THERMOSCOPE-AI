import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Download, Play, Upload } from 'lucide-react';
import { api } from '../api/client';
import type { DetectionInputPayload, HotspotItem, TaxonomyResponse } from '../api/types';
import { useConsoleStore } from '../store/useConsoleStore';
import { DataTable, type ColumnDef } from '../components/ui/DataTable';
import {
  Button,
  FilterChip,
  Meter,
  PanelCard,
  StatusChip,
  formatDistance,
  severityTone,
} from '../components/ui/primitives';

const SAMPLE_BATCH_JSON = JSON.stringify(
  [
    {
      latitude: 21.1051,
      longitude: 72.6438,
      frp: 38.4,
      bright_ti4: 352.0,
      bright_ti5: 301.0,
      acq_date: '2026-09-05',
      acq_time: '1345',
      satellite: 'N20',
      daynight: 'D',
      confidence: 'high',
    },
  ],
  null,
  2,
);

/** Data Explorer: FilterChip bar + 28px-row paginated DataTable + 272px live Batch Analyzer drawer. */
export function ExplorerView({ taxonomy }: { taxonomy?: TaxonomyResponse }) {
  const filterLabels = useConsoleStore((s) => s.filterLabels);
  const toggleLabelFilter = useConsoleStore((s) => s.toggleLabelFilter);
  const resetFilters = useConsoleStore((s) => s.resetFilters);
  const selectHotspot = useConsoleStore((s) => s.selectHotspot);
  const setMode = useConsoleStore((s) => s.setMode);
  const showToast = useConsoleStore((s) => s.showToast);

  const [offset, setOffset] = useState(0);
  const limit = 50;
  const [batchOpen, setBatchOpen] = useState(true);
  const [batchText, setBatchText] = useState(SAMPLE_BATCH_JSON);
  const [batchResults, setBatchResults] = useState<HotspotItem[]>([]);

  const listQuery = useQuery({
    queryKey: ['hotspots-table', filterLabels, offset],
    queryFn: () =>
      api.hotspots({
        labels: filterLabels.length ? filterLabels : undefined,
        limit,
        offset,
      }),
  });

  const batchMutation = useMutation({
    mutationFn: () => {
      const parsed = JSON.parse(batchText) as DetectionInputPayload[];
      if (!Array.isArray(parsed) || parsed.length === 0) {
        throw new Error('Provide a non-empty JSON array of detections.');
      }
      return api.analyzeBatch(parsed);
    },
    onSuccess: (res) => {
      setBatchResults(res.items);
      showToast(`Analyzed ${res.count} detection(s) via /api/v1/analysis/batch`, 'success');
    },
    onError: (err) => {
      showToast(err instanceof Error ? err.message : 'Batch analysis failed', 'critical');
    },
  });

  const rows = listQuery.data?.items ?? [];
  const total = listQuery.data?.total ?? 0;

  const columns: ColumnDef<HotspotItem>[] = [
    { key: 'id', header: 'ID', render: (r) => <span className="font-mono font-semibold">#{r.id}</span> },
    { key: 'date', header: 'Acquired (UTC)', render: (r) => <span className="tabular">{r.acq_date} {r.acq_time}</span> },
    {
      key: 'class',
      header: 'Classification',
      render: (r) => (
        <span className="inline-flex items-center gap-1.5">
          <span
            className="size-2 rounded-pill shrink-0"
            style={{ backgroundColor: r.classification.color_hex }}
          />
          <span>{r.classification.display_name}</span>
        </span>
      ),
    },
    {
      key: 'severity',
      header: 'Severity',
      render: (r) => (
        <StatusChip
          label={r.classification.risk.severity}
          tone={severityTone(r.classification.risk.severity)}
        />
      ),
    },
    {
      key: 'hazard',
      header: 'Hazard',
      align: 'right',
      render: (r) => r.classification.risk.hazard_score.toFixed(0),
    },
    {
      key: 'frp',
      header: 'FRP (MW)',
      align: 'right',
      render: (r) => (r.frp !== null ? r.frp.toFixed(1) : '—'),
    },
    {
      key: 'ind',
      header: 'Industry',
      align: 'right',
      render: (r) => formatDistance(r.spatial_context.industry?.distance_m),
    },
    {
      key: 'prov',
      header: 'Provenance',
      render: (r) => <span className="text-micro text-ink-2">{r.classification.label_provenance}</span>,
    },
  ];

  const exportCsv = () => {
    const header = 'id,acq_date,acq_time,latitude,longitude,frp,label,severity,hazard_score,provenance';
    const body = rows.map(
      (r) =>
        `${r.id},${r.acq_date},${r.acq_time},${r.latitude},${r.longitude},${r.frp ?? ''},${r.classification.final_label},${r.classification.risk.severity},${r.classification.risk.hazard_score},${r.classification.label_provenance}`,
    );
    const blob = new Blob([[header, ...body].join('\n')], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `thermoscope_explorer_page_${offset}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main
      style={{ gridArea: 'body' }}
      className="bg-canvas flex min-h-0 overflow-hidden mode-fade"
    >
      {/* Left / Main Table Workspace */}
      <div className="flex-1 flex flex-col min-w-0 p-3 gap-2 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 bg-surface border border-line rounded px-2.5 py-1.5 shrink-0">
          <div className="flex flex-wrap items-center gap-1">
            {(taxonomy?.classes ?? []).map((c) => (
              <FilterChip
                key={c.key}
                label={c.short_label}
                active={filterLabels.includes(c.key)}
                onClick={() => {
                  setOffset(0);
                  toggleLabelFilter(c.key);
                }}
              />
            ))}
            {filterLabels.length > 0 && (
              <Button size="sm" variant="ghost" onClick={resetFilters}>
                Clear
              </Button>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <Button size="sm" variant="secondary" onClick={exportCsv}>
              <Download className="size-3" /> CSV
            </Button>
            <Button
              size="sm"
              variant={batchOpen ? 'dark' : 'secondary'}
              onClick={() => setBatchOpen((v) => !v)}
            >
              <Upload className="size-3" /> Batch Analyzer
            </Button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-auto">
          <DataTable
            columns={columns}
            rows={rows}
            rowKey={(r) => r.id}
            onRowClick={(r) => {
              setMode('map');
              selectHotspot(r.id, { lat: r.latitude, lon: r.longitude, zoom: 11 });
            }}
          />
        </div>

        {/* Compact pager */}
        <div className="flex items-center justify-between text-label text-ink-2 shrink-0">
          <span className="tabular">
            Showing {rows.length ? offset + 1 : 0}–{offset + rows.length} of {total.toLocaleString()}
          </span>
          <div className="flex items-center gap-1.5">
            <Button
              size="sm"
              variant="secondary"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              Prev
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              Next
            </Button>
          </div>
        </div>
      </div>

      {/* Right 272px Live Batch Analyzer Drawer (replaces v1 disabled stub!) */}
      {batchOpen && (
        <aside className="w-rail bg-canvas border-l border-line p-2 space-y-2 overflow-y-auto shrink-0">
          <PanelCard title="Live Batch Analyzer" suffix="POST /analysis/batch">
            <p className="text-micro text-ink-2 mb-2">
              Paste a JSON array of detections to classify on demand with the live SpatialIndex and model.
            </p>
            <textarea
              rows={8}
              value={batchText}
              onChange={(e) => setBatchText(e.target.value)}
              className="w-full p-2 rounded bg-raised border border-line font-mono text-micro text-ink focus:outline-none focus:border-line-focus"
            />
            <div className="mt-2 space-y-2">
              <Button
                variant="primary"
                className="w-full"
                disabled={batchMutation.isPending}
                onClick={() => batchMutation.mutate()}
              >
                <Play className="size-3" /> Analyze Batch
              </Button>
              {batchMutation.isPending && <Meter pct={65} tone="accent" />}
            </div>
          </PanelCard>

          {batchResults.length > 0 && (
            <PanelCard title={`Results (${batchResults.length})`}>
              <div className="space-y-1.5">
                {batchResults.map((item, idx) => (
                  <div key={idx} className="bg-raised border border-line rounded p-2 text-micro">
                    <div className="flex items-center justify-between gap-1">
                      <strong className="text-ink">{item.classification.display_name}</strong>
                      <StatusChip
                        label={item.classification.risk.severity}
                        tone={severityTone(item.classification.risk.severity)}
                      />
                    </div>
                    <div className="text-ink-muted tabular mt-0.5">
                      FRP {item.frp?.toFixed(1) ?? '—'} MW · Hazard {item.classification.risk.hazard_score.toFixed(0)}
                    </div>
                  </div>
                ))}
              </div>
            </PanelCard>
          )}
        </aside>
      )}
    </main>
  );
}
