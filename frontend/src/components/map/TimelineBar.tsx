import { useEffect } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react';
import { useConsoleStore } from '../../store/useConsoleStore';
import type { TimeSlot } from './timeBuckets';

/** 84px TimelineBar over acquisition time with Space play/pause and arrow-key stepping. */
export function TimelineBar({ slots }: { slots: TimeSlot[] }) {
  const playheadIndex = useConsoleStore((s) => s.playheadIndex);
  const setPlayheadIndex = useConsoleStore((s) => s.setPlayheadIndex);
  const isPlaying = useConsoleStore((s) => s.isPlaying);
  const setPlaying = useConsoleStore((s) => s.setPlaying);
  const playbackSpeed = useConsoleStore((s) => s.playbackSpeed);
  const setPlaybackSpeed = useConsoleStore((s) => s.setPlaybackSpeed);

  const maxIdx = Math.max(0, slots.length - 1);
  const clampedIdx = Math.min(playheadIndex, maxIdx);
  const current = slots[clampedIdx];

  // Auto-advance timer when playing
  useEffect(() => {
    if (!isPlaying || slots.length <= 1) return;
    const ms = Math.max(250, Math.round(900 / playbackSpeed));
    const t = window.setInterval(() => {
      const cur = useConsoleStore.getState().playheadIndex;
      if (cur >= maxIdx) {
        setPlaying(false);
      } else {
        setPlayheadIndex(cur + 1);
      }
    }, ms);
    return () => window.clearInterval(t);
  }, [isPlaying, playbackSpeed, maxIdx, slots.length, setPlayheadIndex, setPlaying]);

  // Keyboard shortcuts: Space (play/pause), Left/Right (step)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (useConsoleStore.getState().activeMode !== 'map') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying(!useConsoleStore.getState().isPlaying);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setPlayheadIndex(Math.min(maxIdx, useConsoleStore.getState().playheadIndex + 1));
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setPlayheadIndex(Math.max(0, useConsoleStore.getState().playheadIndex - 1));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [maxIdx, setPlayheadIndex, setPlaying]);

  const pct = maxIdx > 0 ? (clampedIdx / maxIdx) * 100 : 100;
  const rangeText =
    slots.length > 0 ? `${slots[0].label} – ${slots[slots.length - 1].label} UTC` : 'No acquisitions';

  return (
    <section
      style={{ gridArea: 'time' }}
      className="h-timeline bg-surface border-t border-r border-line px-3 py-2 flex flex-col justify-between select-none"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-title text-ink">Timeline</span>
          {current && (
            <span className="px-1.5 py-0.5 rounded bg-accent text-ink-inverse text-micro font-semibold tabular">
              {current.label} UTC
            </span>
          )}
        </div>
        <span className="text-micro tabular text-ink-muted">{rangeText}</span>
      </div>

      <div className="flex items-center gap-2.5">
        {/* Transport buttons */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setPlaying(!isPlaying)}
            disabled={slots.length <= 1}
            aria-label={isPlaying ? 'Pause timeline' : 'Play timeline'}
            className="grid size-7 place-items-center rounded bg-control hover:bg-ink text-ink-inverse disabled:opacity-45"
          >
            {isPlaying ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
          </button>

          <button
            type="button"
            onClick={() => setPlayheadIndex(Math.max(0, clampedIdx - 1))}
            disabled={clampedIdx <= 0}
            aria-label="Previous 6-hour window"
            className="grid size-6 place-items-center rounded bg-gutter hover:bg-hover border border-line text-ink disabled:opacity-45"
          >
            <ChevronLeft className="size-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setPlayheadIndex(Math.min(maxIdx, clampedIdx + 1))}
            disabled={clampedIdx >= maxIdx}
            aria-label="Next 6-hour window"
            className="grid size-6 place-items-center rounded bg-gutter hover:bg-hover border border-line text-ink disabled:opacity-45"
          >
            <ChevronRight className="size-3.5" />
          </button>

          <select
            value={playbackSpeed}
            onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
            aria-label="Playback speed"
            className="h-6 px-1.5 rounded bg-gutter border border-line text-micro tabular text-ink focus:outline-none"
          >
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={2}>2×</option>
          </select>
        </div>

        {/* Scrubber track with event density ticks */}
        <div className="relative flex-1 flex flex-col justify-center">
          <div className="relative h-4 flex items-center">
            <div className="w-full h-1 bg-line-strong rounded-pill relative overflow-hidden">
              <div className="h-full bg-control" style={{ width: `${pct}%` }} />
            </div>

            {/* Event ticks */}
            {slots.length > 1 &&
              slots.map((s, idx) => (
                <span
                  key={s.key}
                  style={{ left: `${(idx / maxIdx) * 100}%` }}
                  className={`absolute top-0.5 w-0.5 -translate-x-1/2 rounded-pill pointer-events-none ${
                    s.highHazardCount > 0 ? 'h-3 bg-critical' : 'h-2 bg-accent/60'
                  }`}
                />
              ))}

            <input
              type="range"
              min={0}
              max={maxIdx}
              value={clampedIdx}
              onChange={(e) => setPlayheadIndex(Number(e.target.value))}
              aria-label="Acquisition timeline scrubber"
              className="absolute inset-0 w-full opacity-0 cursor-pointer"
            />

            {/* Rust playhead dot */}
            <span
              style={{ left: `${pct}%` }}
              className="absolute size-3 -translate-x-1/2 rounded-pill bg-accent border-2 border-raised pointer-events-none"
            />
          </div>

          <div className="flex justify-between text-micro tabular text-ink-muted mt-0.5">
            <span>{slots[0]?.label ?? ''}</span>
            <span>{slots[Math.floor(slots.length / 2)]?.label ?? ''}</span>
            <span>{slots[slots.length - 1]?.label ?? ''}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
