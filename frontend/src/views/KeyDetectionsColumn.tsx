import { Flame } from 'lucide-react';
import type { HotspotGeoJSON } from '../api/types';
import { useConsoleStore } from '../store/useConsoleStore';
import { EntityRow, severityTone } from '../components/ui/primitives';
import { featureSlotKey, type TimeSlot } from '../components/map/timeBuckets';

/** 192px right-hand Key Detections column in the bottom dock (PDF Section 3/4A). */
export function KeyDetectionsColumn({
  features,
  timeSlots,
}: {
  features: HotspotGeoJSON['features'];
  timeSlots: TimeSlot[];
}) {
  const selectedId = useConsoleStore((s) => s.selectedId);
  const selectHotspot = useConsoleStore((s) => s.selectHotspot);
  const setPlayheadIndex = useConsoleStore((s) => s.setPlayheadIndex);

  // Rank highest-hazard & highest-FRP detections at top
  const topEvents = [...features]
    .sort(
      (a, b) =>
        b.properties.hazard_score - a.properties.hazard_score ||
        (b.properties.frp ?? 0) - (a.properties.frp ?? 0),
    )
    .slice(0, 30);

  return (
    <section
      style={{ gridArea: 'events' }}
      className="w-events bg-gutter border-t border-line flex flex-col min-h-0 overflow-hidden"
    >
      <header className="px-2.5 py-1.5 bg-gutter border-b border-line flex items-center justify-between shrink-0">
        <span className="text-title text-ink">Key Detections</span>
        <span className="text-micro tabular text-ink-muted">{features.length}</span>
      </header>
      <div className="flex-1 overflow-y-auto bg-surface">
        {topEvents.length === 0 ? (
          <p className="text-label text-ink-muted p-3 text-center">No detections loaded.</p>
        ) : (
          topEvents.map((f) => {
            const p = f.properties;
            const slotIdx = timeSlots.findIndex(
              (s) => s.key === featureSlotKey(p.acq_date, p.acq_time),
            );
            return (
              <EntityRow
                key={p.id}
                id={`#${p.id}`}
                name={p.frp !== null ? `${p.frp.toFixed(1)} MW` : '—'}
                subline={`${p.display_name} · ${p.acq_date.slice(5)} ${p.acq_time}`}
                icon={<Flame className="size-3.5" />}
                chip={{ label: p.severity, tone: severityTone(p.severity) }}
                selected={selectedId === p.id}
                onSelect={() => {
                  selectHotspot(p.id, {
                    lat: f.geometry.coordinates[1],
                    lon: f.geometry.coordinates[0],
                    zoom: 10.5,
                  });
                  if (slotIdx >= 0) setPlayheadIndex(slotIdx);
                }}
              />
            );
          })
        )}
      </div>
    </section>
  );
}
