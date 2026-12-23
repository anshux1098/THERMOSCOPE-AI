import { Flame, Layers, ShieldAlert, Target } from 'lucide-react';
import type { HotspotItem, TaxonomyResponse } from '../api/types';
import { RailTab, useConsoleStore } from '../store/useConsoleStore';
import {
  Button,
  EmptyState,
  FilterChip,
  KeyValueList,
  KpiCell,
  LayerRow,
  LogList,
  Meter,
  PanelCard,
  StatusChip,
  formatDistance,
  priorityTone,
  severityTone,
} from '../components/ui/primitives';

const TABS: { key: RailTab; label: string }[] = [
  { key: 'layers', label: 'Layers' },
  { key: 'inspector', label: 'Inspector' },
  { key: 'evidence', label: 'Evidence' },
  { key: 'notes', label: 'Notes' },
];

export function MapRightRail({
  detail,
  taxonomy,
}: {
  detail?: HotspotItem;
  taxonomy?: TaxonomyResponse;
}) {
  const railTab = useConsoleStore((s) => s.railTab);
  const setRailTab = useConsoleStore((s) => s.setRailTab);
  const layers = useConsoleStore((s) => s.layers);
  const toggleLayer = useConsoleStore((s) => s.toggleLayer);
  const setLayerOpacity = useConsoleStore((s) => s.setLayerOpacity);
  const filterLabels = useConsoleStore((s) => s.filterLabels);
  const toggleLabelFilter = useConsoleStore((s) => s.toggleLabelFilter);
  const resetFilters = useConsoleStore((s) => s.resetFilters);
  const setMode = useConsoleStore((s) => s.setMode);

  const cls = detail?.classification;

  return (
    <aside
      style={{ gridArea: 'rail' }}
      className="w-rail bg-canvas border-l border-line flex flex-col min-h-0 overflow-hidden"
    >
      {/* 4 compact rail tabs with 2px rust underline on active tab */}
      <div className="grid grid-cols-4 bg-surface border-b border-line shrink-0">
        {TABS.map((t) => {
          const active = railTab === t.key;
          return (
            <button
              key={t.key}
              type="button"
              onClick={() => setRailTab(t.key)}
              className={`h-8 text-label transition-colors relative ${
                active
                  ? 'font-semibold text-ink bg-surface after:absolute after:inset-x-0 after:bottom-0 after:h-[2px] after:bg-accent'
                  : 'text-ink-2 hover:text-ink hover:bg-hover'
              }`}
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {/* Scrollable stacked flat PanelCards (8px rail inset) */}
      <div className="flex-1 overflow-y-auto p-2 space-y-2 mode-fade" key={railTab}>
        {railTab === 'layers' && (
          <>
            <PanelCard title="Map Layers" flush>
              {layers.map((l) => (
                <LayerRow
                  key={l.id}
                  label={l.label}
                  color={l.color}
                  visible={l.visible}
                  opacity={l.opacity}
                  onToggle={() => toggleLayer(l.id)}
                  onOpacityChange={(v) => setLayerOpacity(l.id, v)}
                />
              ))}
            </PanelCard>

            {taxonomy && (
              <PanelCard
                title="Class Filter"
                action={
                  filterLabels.length > 0 ? (
                    <button
                      type="button"
                      onClick={resetFilters}
                      className="text-micro text-accent hover:underline"
                    >
                      Reset
                    </button>
                  ) : null
                }
              >
                <div className="flex flex-wrap gap-1.5">
                  {taxonomy.classes.map((c) => (
                    <FilterChip
                      key={c.key}
                      label={c.short_label}
                      active={filterLabels.includes(c.key)}
                      onClick={() => toggleLabelFilter(c.key)}
                    />
                  ))}
                </div>
              </PanelCard>
            )}
          </>
        )}

        {railTab === 'inspector' &&
          (detail && cls ? (
            <>
              <PanelCard
                title={`Detection #${detail.id}`}
                action={
                  <StatusChip
                    label={cls.risk.severity}
                    tone={severityTone(cls.risk.severity)}
                  />
                }
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="inline-flex items-center gap-1.5 text-body font-semibold text-ink">
                    <span
                      className="size-2.5 rounded-pill"
                      style={{ backgroundColor: cls.color_hex }}
                    />
                    {cls.display_name}
                  </span>
                  <StatusChip
                    label={cls.risk.review_priority.replace('_', ' ')}
                    tone={priorityTone(cls.risk.review_priority)}
                  />
                </div>

                {/* 3x2 tabular KPI grid */}
                <div className="grid grid-cols-3 gap-1.5">
                  <KpiCell
                    label="FRP"
                    value={detail.frp !== null ? detail.frp.toFixed(1) : '—'}
                    unit="MW"
                    tone={(detail.frp ?? 0) >= 20 ? 'critical' : 'neutral'}
                  />
                  <KpiCell
                    label="Bright I4"
                    value={detail.bright_ti4 !== null ? Math.round(detail.bright_ti4) : '—'}
                    unit="Kelvin"
                  />
                  <KpiCell
                    label="Hazard"
                    value={cls.risk.hazard_score.toFixed(0)}
                    unit="/ 100"
                    tone={cls.risk.hazard_score >= 50 ? 'critical' : 'neutral'}
                  />
                  <KpiCell
                    label="Persist"
                    value={detail.persistence.active_days_30d}
                    unit="days / 30d"
                  />
                  <KpiCell
                    label="Industry"
                    value={formatDistance(detail.spatial_context.industry?.distance_m)}
                    unit="nearest"
                  />
                  <KpiCell
                    label="Conf."
                    value={
                      cls.classification_confidence !== null
                        ? `${Math.round(cls.classification_confidence * 100)}%`
                        : '—'
                    }
                    unit={cls.label_provenance.replace('_', ' ')}
                  />
                </div>
              </PanelCard>

              <PanelCard title="Spatial Context" suffix="(7 categories)">
                <KeyValueList
                  rows={[
                    { label: 'Industry', value: formatDistance(detail.spatial_context.industry?.distance_m) },
                    { label: 'Refinery', value: formatDistance(detail.spatial_context.refinery?.distance_m) },
                    { label: 'Oil & Gas', value: formatDistance(detail.spatial_context.oil_gas?.distance_m) },
                    { label: 'Mining', value: formatDistance(detail.spatial_context.mining?.distance_m) },
                    { label: 'Power Plant', value: formatDistance(detail.spatial_context.power_plant?.distance_m) },
                    { label: 'Forest', value: formatDistance(detail.spatial_context.forest?.distance_m) },
                    { label: 'Agriculture', value: formatDistance(detail.spatial_context.agriculture?.distance_m) },
                    { label: 'Landcover', value: detail.worldcover_label },
                  ]}
                />
              </PanelCard>

              <PanelCard title="Telemetry">
                <KeyValueList
                  rows={[
                    {
                      label: 'Coordinates',
                      value: `${detail.latitude.toFixed(4)}°N, ${detail.longitude.toFixed(4)}°E`,
                    },
                    { label: 'Acquired', value: `${detail.acq_date} ${detail.acq_time} UTC` },
                    { label: 'Satellite', value: `${detail.satellite} (${detail.daynight ?? '?'})` },
                    { label: 'ΔT (I4 − I5)', value: detail.delta_t !== null ? `${detail.delta_t.toFixed(1)} K` : '—' },
                  ]}
                />
              </PanelCard>
            </>
          ) : (
            <EmptyState
              icon={<Target className="size-4" />}
              title="No detection selected"
              hint="Click any hotspot on the map or in the Key Detections list to inspect spatial context and thermal telemetry."
            />
          ))}

        {railTab === 'evidence' &&
          (detail && cls ? (
            <>
              <PanelCard title="Decision Provenance">
                <KeyValueList
                  rows={[
                    { label: 'Status', value: cls.decision_status },
                    { label: 'Provenance', value: cls.label_provenance },
                    { label: 'Conflict', value: cls.conflict ? 'Yes (review required)' : 'No' },
                    {
                      label: 'Active Rules',
                      value: `${cls.rule_engine.active_votes} / ${cls.rule_engine.total_rules}`,
                    },
                  ]}
                />
              </PanelCard>

              <PanelCard title="Explanation & Risk Factors">
                <ul className="space-y-1.5 text-label text-ink-2">
                  {cls.explanation.map((line, i) => (
                    <li key={i} className="flex items-start gap-1.5">
                      <Flame className="size-3 text-accent mt-0.5 shrink-0" />
                      <span>{line}</span>
                    </li>
                  ))}
                  {cls.risk.factors.map((f, i) => (
                    <li key={`f-${i}`} className="flex items-start gap-1.5">
                      <ShieldAlert className="size-3 text-warning mt-0.5 shrink-0" />
                      <span>{f}</span>
                    </li>
                  ))}
                </ul>
              </PanelCard>

              {cls.model_engine && (
                <PanelCard title="Model Probabilities">
                  <div className="space-y-1.5">
                    {Object.entries(cls.model_engine.probabilities)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 5)
                      .map(([k, prob]) => (
                        <div key={k} className="space-y-0.5">
                          <div className="flex justify-between text-micro tabular">
                            <span className="text-ink-2">{k}</span>
                            <span className="font-semibold text-ink">{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <Meter pct={prob * 100} tone={k === cls.final_label ? 'accent' : 'info'} />
                        </div>
                      ))}
                  </div>
                </PanelCard>
              )}
            </>
          ) : (
            <EmptyState
              icon={<Layers className="size-4" />}
              title="Select a hotspot"
              hint="Rule votes, ML probabilities, and risk factors appear here once a detection is selected."
            />
          ))}

        {railTab === 'notes' &&
          (detail ? (
            <>
              <PanelCard
                title="Analyst Reviews"
                flush
                action={
                  <Button size="sm" variant="primary" onClick={() => setMode('review')}>
                    Open Review
                  </Button>
                }
              >
                <LogList
                  emptyText="No analyst gold reviews recorded for this detection yet."
                  items={(detail.reviews ?? []).map((r) => ({
                    id: r.id,
                    dotColor: '#6F8756',
                    title: `${r.label} · ${r.reviewer}`,
                    subline: r.notes || 'Verified by analyst',
                    time: r.reviewed_at.slice(11, 16),
                  }))}
                />
              </PanelCard>
            </>
          ) : (
            <EmptyState
              icon={<Target className="size-4" />}
              title="No review history"
              hint="Select a detection to view or record analyst verification notes."
            />
          ))}
      </div>
    </aside>
  );
}
