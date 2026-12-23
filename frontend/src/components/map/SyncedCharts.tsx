import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from 'recharts';
import { useConsoleStore } from '../../store/useConsoleStore';
import type { TimeSlot } from './timeBuckets';

interface MiniChartProps {
  title: string;
  unit: string;
  data: TimeSlot[];
  dataKey: keyof Pick<TimeSlot, 'count' | 'maxFrp' | 'highHazardCount'>;
  stroke: string;
  fill: string;
  currentLabel?: string;
  currentVal?: number;
}

function MiniChart({
  title,
  unit,
  data,
  dataKey,
  stroke,
  fill,
  currentLabel,
  currentVal,
}: MiniChartProps) {
  return (
    <div className="bg-surface px-2.5 py-1.5 flex flex-col min-w-0">
      <div className="flex items-baseline justify-between gap-2 mb-0.5">
        <span className="text-body font-semibold text-ink truncate">
          {title} <span className="font-normal text-ink-muted">({unit})</span>
        </span>
        {currentVal !== undefined && (
          <span className="text-label tabular font-semibold text-ink shrink-0">{currentVal}</span>
        )}
      </div>
      <div className="flex-1 min-h-0">
        {data.length === 0 ? (
          <div className="h-full grid place-items-center text-micro text-ink-muted">No series</div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 4, right: 4, left: -24, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#D4CDBD" strokeDasharray="0" />
              <XAxis
                dataKey="label"
                tick={{ fontSize: 9, fill: '#8A8479' }}
                tickLine={false}
                axisLine={{ stroke: '#CFCBB8' }}
                minTickGap={28}
              />
              <YAxis
                tick={{ fontSize: 9, fill: '#8A8479' }}
                tickLine={false}
                axisLine={false}
                tickCount={3}
              />
              <Area
                type="monotone"
                dataKey={dataKey}
                stroke={stroke}
                strokeWidth={1.5}
                fill={fill}
                fillOpacity={0.42}
                isAnimationActive={false}
              />
              {currentLabel && (
                <ReferenceLine x={currentLabel} stroke="#211B12" strokeWidth={1} />
              )}
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}

/** 3 compact 112px charts separated by 1px line dividers, synced to TimelineBar playhead. */
export function SyncedCharts({ slots }: { slots: TimeSlot[] }) {
  const playheadIndex = useConsoleStore((s) => s.playheadIndex);
  const current = slots[Math.min(playheadIndex, Math.max(0, slots.length - 1))];

  return (
    <section
      style={{ gridArea: 'charts' }}
      className="h-charts bg-line border-t border-r border-line grid grid-cols-3 gap-px"
    >
      <MiniChart
        title="Detections"
        unit="6h"
        data={slots}
        dataKey="count"
        stroke="#C9775A"
        fill="#C9775A"
        currentLabel={current?.label}
        currentVal={current?.count}
      />
      <MiniChart
        title="Peak FRP"
        unit="MW"
        data={slots}
        dataKey="maxFrp"
        stroke="#C72D34"
        fill="#C72D34"
        currentLabel={current?.label}
        currentVal={current?.maxFrp}
      />
      <MiniChart
        title="High Hazard"
        unit="events"
        data={slots}
        dataKey="highHazardCount"
        stroke="#6F7452"
        fill="#6F7452"
        currentLabel={current?.label}
        currentVal={current?.highHazardCount}
      />
    </section>
  );
}
