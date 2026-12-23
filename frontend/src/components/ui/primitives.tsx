import React from 'react';
import { X } from 'lucide-react';

export type Tone = 'success' | 'warning' | 'critical' | 'info' | 'neutral';

const CHIP_TONES: Record<Tone, string> = {
  critical: 'bg-critical/15 text-critical border-critical/30',
  warning: 'bg-warning/15 text-warning border-warning/30',
  success: 'bg-success/15 text-success border-success/30',
  info: 'bg-info/15 text-info border-info/30',
  neutral: 'bg-gutter text-ink-2 border-line',
};

export function severityTone(severity: string): Tone {
  if (severity === 'critical') return 'critical';
  if (severity === 'high') return 'critical';
  if (severity === 'medium') return 'warning';
  if (severity === 'low') return 'success';
  return 'neutral';
}

export function priorityTone(priority: string): Tone {
  if (priority === 'p1_urgent') return 'critical';
  if (priority === 'p2_high') return 'warning';
  if (priority === 'p3_normal') return 'info';
  return 'neutral';
}

export function formatDistance(meters: number | null | undefined): string {
  if (meters === null || meters === undefined || meters >= 999_000) return '—';
  if (meters < 1000) return `${Math.round(meters)} m`;
  return `${(meters / 1000).toFixed(1)} km`;
}

/* -------------------------------------------------------------------------- */
/* Button (28px high, radius 4px, 11px medium)                                */
/* -------------------------------------------------------------------------- */
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'dark' | 'ghost';
  size?: 'sm' | 'md';
}

export function Button({
  variant = 'secondary',
  size = 'md',
  className = '',
  children,
  ...rest
}: ButtonProps) {
  const styles: Record<NonNullable<ButtonProps['variant']>, string> = {
    primary: 'bg-accent hover:bg-accent-hover text-ink-inverse border border-accent',
    secondary: 'bg-gutter hover:bg-hover text-ink border border-line',
    dark: 'bg-control hover:bg-ink text-ink-inverse border border-control',
    ghost: 'bg-transparent hover:bg-hover text-ink-2 border border-transparent',
  };
  const sizing = size === 'sm' ? 'h-6 px-2 text-micro' : 'h-7 px-2.5 text-label';
  return (
    <button
      type="button"
      className={`inline-flex items-center justify-center gap-1.5 rounded font-medium transition-colors disabled:opacity-45 disabled:pointer-events-none ${sizing} ${styles[variant]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* PanelCard (flat surface, 1px line border, 4px radius, zero shadow)         */
/* -------------------------------------------------------------------------- */
export function PanelCard({
  title,
  suffix,
  action,
  flush = false,
  className = '',
  children,
}: {
  title?: string;
  suffix?: string;
  action?: React.ReactNode;
  flush?: boolean;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <section
      className={`bg-surface border border-line rounded overflow-hidden ${className}`}
    >
      {title && (
        <header className="flex items-center justify-between gap-2 px-3 py-1.5 bg-gutter border-b border-line">
          <div className="flex items-baseline gap-1.5 min-w-0">
            <h3 className="text-title text-ink truncate">{title}</h3>
            {suffix && <span className="text-label text-ink-muted font-normal truncate">{suffix}</span>}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </header>
      )}
      <div className={flush ? '' : 'p-3'}>{children}</div>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* KpiCell (16px/600 tabular-nums, unit on its own 10px line)                 */
/* -------------------------------------------------------------------------- */
export function KpiCell({
  label,
  value,
  unit,
  tone = 'neutral',
  icon,
}: {
  label: string;
  value: string | number;
  unit?: string;
  tone?: 'neutral' | 'critical' | 'warning' | 'success';
  icon?: React.ReactNode;
}) {
  const valueColor =
    tone === 'critical'
      ? 'text-critical'
      : tone === 'warning'
        ? 'text-warning'
        : tone === 'success'
          ? 'text-success'
          : 'text-ink';
  return (
    <div className="bg-raised border border-line rounded p-2">
      <div className="flex items-center gap-1 text-micro text-ink-muted uppercase tracking-[0.06em] font-semibold">
        {icon && <span className="shrink-0">{icon}</span>}
        <span className="truncate">{label}</span>
      </div>
      <div className={`mt-1 text-kpi tabular ${valueColor}`}>{value}</div>
      {unit && <div className="text-micro text-ink-muted mt-0.5">{unit}</div>}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* KeyValueList (96px muted label column + value column)                      */
/* -------------------------------------------------------------------------- */
export function KeyValueList({
  rows,
}: {
  rows: { label: string; value: React.ReactNode; dotColor?: string }[];
}) {
  return (
    <dl className="divide-y divide-line-subtle text-body">
      {rows.map((r) => (
        <div key={r.label} className="grid grid-cols-[104px_minmax(0,1fr)] items-center gap-2 py-1">
          <dt className="text-ink-muted truncate">{r.label}</dt>
          <dd className="text-ink tabular flex items-center justify-end gap-1.5 text-right truncate">
            {r.dotColor && (
              <span
                className="inline-block size-2 rounded-pill shrink-0"
                style={{ backgroundColor: r.dotColor }}
              />
            )}
            <span className="truncate">{r.value}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

/* -------------------------------------------------------------------------- */
/* StatusChip (10px semibold on 12% tint, radius 4px)                         */
/* -------------------------------------------------------------------------- */
export function StatusChip({ label, tone = 'neutral' }: { label: string; tone?: Tone }) {
  return (
    <span
      className={`inline-flex items-center px-1.5 py-0.5 rounded border text-micro font-semibold uppercase tracking-[0.04em] whitespace-nowrap ${CHIP_TONES[tone]}`}
    >
      {label}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* FilterChip (24px high, radius 4px, active accent-soft with x)              */
/* -------------------------------------------------------------------------- */
export function FilterChip({
  label,
  active,
  onClick,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`inline-flex items-center gap-1 h-6 px-2 rounded border text-label font-medium transition-colors ${
        active
          ? 'bg-accent-soft border-accent text-ink'
          : 'bg-surface border-line text-ink-2 hover:bg-hover'
      }`}
    >
      <span>{label}</span>
      {active && <X className="size-3 text-accent" />}
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* Meter (3-4px bar, pill radius)                                             */
/* -------------------------------------------------------------------------- */
export function Meter({
  pct,
  tone = 'accent',
}: {
  pct: number;
  tone?: 'accent' | 'critical' | 'warning' | 'success' | 'info';
}) {
  const clamped = Math.max(0, Math.min(100, pct));
  const fillMap = {
    accent: 'bg-accent',
    critical: 'bg-critical',
    warning: 'bg-warning',
    success: 'bg-success',
    info: 'bg-info',
  };
  return (
    <div className="h-1 w-full bg-gutter rounded-pill overflow-hidden">
      <div
        className={`h-full rounded-pill transition-[width] duration-200 ${fillMap[tone]}`}
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* EntityRow (selected fill + 3px rust left bar + accent icon tile)           */
/* -------------------------------------------------------------------------- */
export interface EntityRowProps {
  id: string;
  name: string;
  subline: string;
  icon: React.ReactNode;
  chip?: { label: string; tone: Tone };
  value?: string;
  selected?: boolean;
  onSelect: () => void;
}

export function EntityRow(p: EntityRowProps) {
  return (
    <button
      type="button"
      onClick={p.onSelect}
      aria-pressed={p.selected}
      className={`relative flex w-full items-center gap-2 px-2 py-1.5 text-left text-body border-b border-line-subtle transition-colors ${
        p.selected
          ? 'bg-selected before:absolute before:inset-y-0 before:left-0 before:w-[3px] before:bg-accent'
          : 'hover:bg-hover'
      }`}
    >
      <span
        className={`grid size-6 shrink-0 place-items-center rounded ${
          p.selected ? 'bg-accent text-ink-inverse' : 'bg-gutter text-ink'
        }`}
      >
        {p.icon}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate">
          <strong className="font-semibold text-ink">{p.id}</strong>{' '}
          <span className="text-ink-2">{p.name}</span>
        </span>
        <span className="block truncate text-micro text-ink-muted">{p.subline}</span>
      </span>
      <span className="text-right text-micro tabular shrink-0 flex flex-col items-end gap-0.5">
        {p.chip && <StatusChip label={p.chip.label} tone={p.chip.tone} />}
        {p.value && <span className="text-ink-2">{p.value}</span>}
      </span>
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* LayerRow (checkbox + swatch + label + opacity slider + %)                  */
/* -------------------------------------------------------------------------- */
export function LayerRow({
  label,
  color,
  visible,
  opacity,
  onToggle,
  onOpacityChange,
}: {
  label: string;
  color: string;
  visible: boolean;
  opacity: number;
  onToggle: () => void;
  onOpacityChange: (val: number) => void;
}) {
  return (
    <div
      className={`flex items-center gap-2 py-1.5 px-2 border-b border-line-subtle transition-opacity duration-swap ${
        visible ? 'opacity-100' : 'opacity-45'
      }`}
    >
      <input
        type="checkbox"
        checked={visible}
        onChange={onToggle}
        className="size-3.5 accent-control rounded-sm cursor-pointer"
        aria-label={`Toggle ${label}`}
      />
      <span
        className="size-4 shrink-0 rounded-sm border border-line-strong"
        style={{ backgroundColor: color }}
      />
      <span className="text-label text-ink truncate flex-1">{label}</span>
      <input
        type="range"
        min={10}
        max={100}
        step={5}
        value={opacity}
        disabled={!visible}
        onChange={(e) => onOpacityChange(Number(e.target.value))}
        className="sand-slider w-14"
        aria-label={`${label} opacity`}
      />
      <span className="text-micro tabular text-ink-muted w-7 text-right">{opacity}%</span>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* EmptyState (raised card, accent icon, one crisp instruction)               */
/* -------------------------------------------------------------------------- */
export function EmptyState({
  icon,
  title,
  hint,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  hint: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="bg-raised border border-line rounded p-4 text-center flex flex-col items-center gap-2">
      <div className="grid size-8 place-items-center rounded bg-accent-soft text-accent">{icon}</div>
      <div className="text-title text-ink">{title}</div>
      <p className="text-label text-ink-2 max-w-[240px]">{hint}</p>
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* LogList (compact dot + title + subline + time)                             */
/* -------------------------------------------------------------------------- */
export function LogList({
  items,
  emptyText = 'No entries yet.',
}: {
  items: { id: string | number; dotColor: string; title: string; subline: string; time: string }[];
  emptyText?: string;
}) {
  if (!items.length) {
    return <p className="text-label text-ink-muted p-3 text-center">{emptyText}</p>;
  }
  return (
    <ul className="divide-y divide-line-subtle">
      {items.map((it) => (
        <li key={it.id} className="flex items-start gap-2 px-2.5 py-1.5 text-label">
          <span
            className="size-2 rounded-pill mt-1 shrink-0"
            style={{ backgroundColor: it.dotColor }}
          />
          <div className="min-w-0 flex-1">
            <div className="text-ink font-medium truncate">{it.title}</div>
            <div className="text-micro text-ink-muted truncate">{it.subline}</div>
          </div>
          <span className="text-micro tabular text-ink-muted shrink-0">{it.time}</span>
        </li>
      ))}
    </ul>
  );
}

/* -------------------------------------------------------------------------- */
/* ToastOverlay (dark warm-black overlay card, bottom right above controls)   */
/* -------------------------------------------------------------------------- */
export function ToastOverlay({
  message,
  tone,
  onClose,
}: {
  message: string;
  tone: 'info' | 'success' | 'warning' | 'critical';
  onClose: () => void;
}) {
  const dot =
    tone === 'critical'
      ? 'bg-critical'
      : tone === 'warning'
        ? 'bg-warning'
        : tone === 'success'
          ? 'bg-success'
          : 'bg-info';
  return (
    <div
      role="status"
      className="fixed bottom-4 right-4 z-50 flex items-center gap-2 px-3 py-2 rounded bg-overlay text-ink-inverse border border-overlay-line shadow-overlay text-label"
    >
      <span className={`size-2 rounded-pill ${dot}`} />
      <span>{message}</span>
      <button
        type="button"
        onClick={onClose}
        className="ml-1 text-ink-inverse/70 hover:text-ink-inverse"
        aria-label="Dismiss notification"
      >
        <X className="size-3.5" />
      </button>
    </div>
  );
}
