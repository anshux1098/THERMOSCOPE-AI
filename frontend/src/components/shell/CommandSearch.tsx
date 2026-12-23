import { useEffect, useState } from 'react';
import { MapPin, Search, X } from 'lucide-react';
import { api } from '../../api/client';
import type { GeocodeResult } from '../../api/types';
import { useConsoleStore } from '../../store/useConsoleStore';

/** 480px surface CommandSearch panel (Ctrl/Cmd+K) backed by /api/v1/geocode + ID jump. */
export function CommandSearch() {
  const open = useConsoleStore((s) => s.commandOpen);
  const setOpen = useConsoleStore((s) => s.setCommandOpen);
  const flyTo = useConsoleStore((s) => s.flyTo);
  const selectHotspot = useConsoleStore((s) => s.selectHotspot);
  const setMode = useConsoleStore((s) => s.setMode);
  const showToast = useConsoleStore((s) => s.showToast);

  const [query, setQuery] = useState('');
  const [results, setResults] = useState<GeocodeResult[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen(!open);
      } else if (e.key === 'Escape' && open) {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, setOpen]);

  useEffect(() => {
    if (!open) return;
    const trimmed = query.trim();
    if (trimmed.length < 2 || /^\d+$/.test(trimmed)) {
      setResults([]);
      return;
    }
    const timer = window.setTimeout(async () => {
      setLoading(true);
      try {
        const res = await api.geocode(trimmed, 5);
        setResults(res.results);
      } catch {
        setResults([]);
      } finally {
        setLoading(false);
      }
    }, 300);
    return () => window.clearTimeout(timer);
  }, [query, open]);

  if (!open) return null;

  const trimmed = query.trim();
  const numericId = /^\d+$/.test(trimmed) ? Number(trimmed) : null;

  const jumpToId = async (id: number) => {
    try {
      const item = await api.hotspotDetail(id);
      setMode('map');
      selectHotspot(item.id, { lat: item.latitude, lon: item.longitude, zoom: 11 });
      setOpen(false);
    } catch {
      showToast(`Detection #${id} not found`, 'warning');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-16 bg-ink/30"
      onClick={() => setOpen(false)}
    >
      <div
        className="w-[480px] max-w-[92vw] bg-surface border border-line-strong rounded shadow-overlay overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 px-3 py-2 bg-raised border-b border-line">
          <Search className="size-3.5 text-ink-muted shrink-0" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && numericId !== null) {
                void jumpToId(numericId);
              }
            }}
            placeholder="Search Indian place (cached Nominatim) or type detection ID (e.g. 307)..."
            className="flex-1 bg-transparent text-body text-ink placeholder:text-ink-muted focus:outline-none"
          />
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="text-ink-muted hover:text-ink"
            aria-label="Close search"
          >
            <X className="size-3.5" />
          </button>
        </div>

        <div className="max-h-72 overflow-y-auto divide-y divide-line-subtle">
          {numericId !== null && (
            <button
              type="button"
              onClick={() => void jumpToId(numericId)}
              className="w-full flex items-center justify-between px-3 py-2 text-left text-body hover:bg-hover"
            >
              <span>
                Jump to detection <strong className="tabular">#{numericId}</strong>
              </span>
              <span className="text-micro text-accent font-semibold">Enter</span>
            </button>
          )}

          {loading && (
            <div className="px-3 py-3 space-y-1.5">
              <div className="h-3 w-3/4 bg-gutter rounded" />
              <div className="h-3 w-1/2 bg-gutter rounded" />
            </div>
          )}

          {!loading &&
            results.map((r, i) => (
              <button
                key={`${r.lat}-${r.lon}-${i}`}
                type="button"
                onClick={() => {
                  setMode('map');
                  flyTo(Number(r.lat), Number(r.lon), 10);
                  setOpen(false);
                }}
                className="w-full flex items-start gap-2 px-3 py-2 text-left hover:bg-hover"
              >
                <MapPin className="size-3.5 text-accent mt-0.5 shrink-0" />
                <div className="min-w-0 flex-1">
                  <div className="text-body text-ink truncate">{r.display_name}</div>
                  <div className="text-micro tabular text-ink-muted">
                    {Number(r.lat).toFixed(4)}° N, {Number(r.lon).toFixed(4)}° E
                  </div>
                </div>
              </button>
            ))}

          {!loading && numericId === null && trimmed.length >= 2 && results.length === 0 && (
            <div className="px-3 py-4 text-center text-label text-ink-muted">
              No matching places found.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
