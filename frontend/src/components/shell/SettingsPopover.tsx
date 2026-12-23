import { KeyRound, User, X } from 'lucide-react';
import { useConsoleStore } from '../../store/useConsoleStore';
import { Button } from '../ui/primitives';

/** Compact settings popover for session-only Analyst/Admin API key & reviewer handle. */
export function SettingsPopover() {
  const open = useConsoleStore((s) => s.settingsOpen);
  const setOpen = useConsoleStore((s) => s.setSettingsOpen);
  const apiKey = useConsoleStore((s) => s.apiKey);
  const setApiKey = useConsoleStore((s) => s.setApiKey);
  const reviewerName = useConsoleStore((s) => s.reviewerName);
  const setReviewerName = useConsoleStore((s) => s.setReviewerName);
  const showToast = useConsoleStore((s) => s.showToast);

  if (!open) return null;

  return (
    <div className="fixed top-[42px] right-3 z-40 w-72 bg-surface border border-line-strong rounded shadow-overlay p-3 space-y-3">
      <div className="flex items-center justify-between border-b border-line pb-1.5">
        <span className="text-title text-ink">Operator Session</span>
        <button
          type="button"
          onClick={() => setOpen(false)}
          className="text-ink-muted hover:text-ink"
          aria-label="Close settings"
        >
          <X className="size-3.5" />
        </button>
      </div>

      <label className="block space-y-1">
        <span className="flex items-center gap-1 text-micro uppercase tracking-[0.06em] font-semibold text-ink-muted">
          <User className="size-3" /> Reviewer Handle
        </span>
        <input
          type="text"
          value={reviewerName}
          onChange={(e) => setReviewerName(e.target.value)}
          placeholder="analyst_name"
          className="w-full h-7 px-2 rounded bg-raised border border-line text-body text-ink focus:outline-none focus:border-line-focus"
        />
      </label>

      <label className="block space-y-1">
        <span className="flex items-center gap-1 text-micro uppercase tracking-[0.06em] font-semibold text-ink-muted">
          <KeyRound className="size-3" /> X-API-Key (Analyst / Admin)
        </span>
        <input
          type="password"
          value={apiKey}
          onChange={(e) => setApiKey(e.target.value)}
          placeholder="Optional in local dev mode"
          className="w-full h-7 px-2 rounded bg-raised border border-line text-body text-ink font-mono focus:outline-none focus:border-line-focus"
        />
        <span className="block text-micro text-ink-muted">
          Kept in memory only — cleared on reload.
        </span>
      </label>

      <div className="flex justify-end gap-1.5 pt-1">
        <Button
          variant="primary"
          size="sm"
          onClick={() => {
            setOpen(false);
            showToast('Operator session updated', 'success');
          }}
        >
          Done
        </Button>
      </div>
    </div>
  );
}
