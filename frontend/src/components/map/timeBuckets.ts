import type { HotspotGeoJSON } from '../../api/types';

export interface TimeSlot {
  key: string;
  label: string;
  count: number;
  maxFrp: number;
  highHazardCount: number;
}

/** Group GeoJSON features into 6-hour acquisition buckets matching Section 4A Timeline ticks. */
export function buildTimeSlots(features: HotspotGeoJSON['features']): TimeSlot[] {
  const map = new Map<string, TimeSlot>();

  for (const f of features) {
    const date = f.properties.acq_date || 'unknown';
    const rawTime = (f.properties.acq_time || '0000').padStart(4, '0');
    const hour = Math.min(23, Math.max(0, parseInt(rawTime.slice(0, 2), 10) || 0));
    const bucketHour = Math.floor(hour / 6) * 6;
    const key = `${date}T${String(bucketHour).padStart(2, '0')}:00`;
    const shortDate = date.length >= 10 ? date.slice(5) : date;
    const label = `${shortDate} ${String(bucketHour).padStart(2, '0')}:00`;

    let slot = map.get(key);
    if (!slot) {
      slot = { key, label, count: 0, maxFrp: 0, highHazardCount: 0 };
      map.set(key, slot);
    }
    slot.count += 1;
    const frp = f.properties.frp ?? 0;
    if (frp > slot.maxFrp) slot.maxFrp = Number(frp.toFixed(1));
    if (f.properties.severity === 'high' || f.properties.severity === 'critical') {
      slot.highHazardCount += 1;
    }
  }

  return Array.from(map.values()).sort((a, b) => a.key.localeCompare(b.key));
}

export function featureSlotKey(acqDate: string, acqTime: string): string {
  const raw = (acqTime || '0000').padStart(4, '0');
  const hour = Math.min(23, Math.max(0, parseInt(raw.slice(0, 2), 10) || 0));
  const bucketHour = Math.floor(hour / 6) * 6;
  return `${acqDate}T${String(bucketHour).padStart(2, '0')}:00`;
}
