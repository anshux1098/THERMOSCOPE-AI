import { describe, expect, it, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { Flame } from 'lucide-react';
import { useConsoleStore } from '../store/useConsoleStore';
import { buildTimeSlots } from '../components/map/timeBuckets';
import { EntityRow, StatusChip, formatDistance } from '../components/ui/primitives';
import type { HotspotGeoJSON } from '../api/types';

describe('useConsoleStore synchronization', () => {
  beforeEach(() => {
    useConsoleStore.getState().resetFilters();
    useConsoleStore.getState().setMode('map');
    useConsoleStore.getState().selectHotspot(null);
  });

  it('switches rail tab to inspector when selecting a hotspot from layers', () => {
    useConsoleStore.getState().setRailTab('layers');
    useConsoleStore.getState().selectHotspot(307, { lat: 21.1, lon: 72.6, zoom: 11 });
    const s = useConsoleStore.getState();
    expect(s.selectedId).toBe(307);
    expect(s.railTab).toBe('inspector');
    expect(s.cameraTarget?.lat).toBe(21.1);
  });

  it('toggles class filters and resets cleanly', () => {
    useConsoleStore.getState().toggleLabelFilter('gas_flare');
    useConsoleStore.getState().toggleLabelFilter('industrial_fire');
    expect(useConsoleStore.getState().filterLabels).toEqual(['gas_flare', 'industrial_fire']);
    useConsoleStore.getState().toggleLabelFilter('gas_flare');
    expect(useConsoleStore.getState().filterLabels).toEqual(['industrial_fire']);
    useConsoleStore.getState().resetFilters();
    expect(useConsoleStore.getState().filterLabels).toEqual([]);
  });
});

describe('buildTimeSlots 6-hour bucketing', () => {
  it('groups features into sorted 6-hour windows with peak FRP and high-hazard count', () => {
    const features: HotspotGeoJSON['features'] = [
      {
        type: 'Feature',
        id: 1,
        geometry: { type: 'Point', coordinates: [72.6, 21.1] },
        properties: {
          id: 1,
          label: 'industrial_fire',
          display_name: 'Industrial Fire',
          color_hex: '#EF4444',
          decision_status: 'probable',
          label_provenance: 'rule_baseline',
          confidence: 0.8,
          severity: 'high',
          hazard_score: 68,
          review_priority: 'p2_high',
          requires_human_review: true,
          conflict: false,
          frp: 62.8,
          bright_ti4: 358,
          acq_date: '2026-09-02',
          acq_time: '0815',
          daynight: 'D',
          satellite: 'N',
        },
      },
      {
        type: 'Feature',
        id: 2,
        geometry: { type: 'Point', coordinates: [72.7, 21.2] },
        properties: {
          id: 2,
          label: 'unclassified',
          display_name: 'Unclassified',
          color_hex: '#64748B',
          decision_status: 'uncertain',
          label_provenance: 'abstained',
          confidence: null,
          severity: 'unknown',
          hazard_score: 10,
          review_priority: 'p3_normal',
          requires_human_review: true,
          conflict: false,
          frp: 4.1,
          bright_ti4: 315,
          acq_date: '2026-09-02',
          acq_time: '0930',
          daynight: 'D',
          satellite: 'N',
        },
      },
    ];
    const slots = buildTimeSlots(features);
    expect(slots).toHaveLength(1);
    expect(slots[0].key).toBe('2026-09-02T06:00');
    expect(slots[0].count).toBe(2);
    expect(slots[0].maxFrp).toBe(62.8);
    expect(slots[0].highHazardCount).toBe(1);
  });
});

describe('warm-sand UI primitives', () => {
  it('formats distances and respects 999 km sentinel', () => {
    expect(formatDistance(null)).toBe('—');
    expect(formatDistance(999_000)).toBe('—');
    expect(formatDistance(450)).toBe('450 m');
    expect(formatDistance(2400)).toBe('2.4 km');
  });

  it('renders EntityRow selection state and StatusChip', () => {
    let clicked = false;
    render(
      <>
        <EntityRow
          id="#307"
          name="62.8 MW"
          subline="Industrial Fire"
          icon={<Flame className="size-3" />}
          chip={{ label: 'high', tone: 'critical' }}
          selected
          onSelect={() => {
            clicked = true;
          }}
        />
        <StatusChip label="confirmed" tone="success" />
      </>,
    );
    const btn = screen.getByRole('button');
    expect(btn).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(btn);
    expect(clicked).toBe(true);
    expect(screen.getByText('confirmed')).toBeInTheDocument();
  });
});
