import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BarChart3 } from 'lucide-react';
import type { StatsResponse, TaxonomyResponse } from '../api/types';
import { EmptyState, KpiCell, PanelCard } from '../components/ui/primitives';

/** Analytics mode: 4-up KPI strip + 2/3-column warm-sand Recharts grid backed by /api/v1/stats. */
export function AnalyticsView({
  stats,
  taxonomy,
}: {
  stats?: StatsResponse;
  taxonomy?: TaxonomyResponse;
}) {
  if (!stats) {
    return (
      <main style={{ gridArea: 'body' }} className="bg-canvas p-6 grid place-items-center">
        <EmptyState
          icon={<BarChart3 className="size-4" />}
          title="Analytics loading"
          hint="Connecting to /api/v1/stats on the FastAPI v2 backend."
        />
      </main>
    );
  }

  const colorMap = Object.fromEntries(
    (taxonomy?.classes ?? []).map((c) => [c.key, c.color_hex]),
  );

  const labelData = Object.entries(stats.by_label).map(([name, value]) => ({
    name,
    value,
    color: colorMap[name] ?? '#BC4A2B',
  }));
  const severityData = Object.entries(stats.by_severity).map(([name, value]) => ({ name, value }));
  const provenanceData = Object.entries(stats.by_provenance).map(([name, value]) => ({
    name,
    value,
  }));
  const dailyData = Object.entries(stats.by_date).map(([date, count]) => ({ date, count }));

  return (
    <main
      style={{ gridArea: 'body' }}
      className="bg-canvas p-3 overflow-y-auto space-y-3 mode-fade"
    >
      {/* 4-up KPI strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
        <KpiCell
          label="Total Detections"
          value={stats.total_detections.toLocaleString()}
          unit={`${stats.db_summary.detections.unique_days} active day(s)`}
        />
        <KpiCell
          label="Needs Human Review"
          value={stats.needs_review.toLocaleString()}
          unit={`${stats.conflicts} rule-vs-ML conflict(s)`}
          tone={stats.conflicts > 0 ? 'critical' : 'warning'}
        />
        <KpiCell
          label="Verified Gold Labels"
          value={stats.db_summary.analyst_reviews.toLocaleString()}
          unit="analyst_reviews table"
          tone="success"
        />
        <KpiCell
          label="Real Reference Sites"
          value={stats.db_summary.sites.real_total.toLocaleString()}
          unit={`${stats.db_summary.sites.synthetic_total} legacy proxies quarantined`}
        />
      </div>

      {/* 2-col Chart Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <PanelCard title="Class Distribution" suffix="(canonical 7-class taxonomy)">
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={labelData} layout="vertical" margin={{ left: 30, right: 16 }}>
                <CartesianGrid horizontal={false} stroke="#D4CDBD" />
                <XAxis type="number" tick={{ fontSize: 10, fill: '#5E574B' }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={125}
                  tick={{ fontSize: 10, fill: '#211B12' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#231C17',
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: 4,
                    color: '#F3EDE4',
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="value" radius={[0, 3, 3, 0]}>
                  {labelData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard title="Daily Detection Volume" suffix="(UTC acquisition date)">
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dailyData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D4CDBD" />
                <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#5E574B' }} />
                <YAxis tick={{ fontSize: 10, fill: '#5E574B' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#231C17',
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: 4,
                    color: '#F3EDE4',
                    fontSize: 11,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="count"
                  stroke="#BC4A2B"
                  fill="#C9775A"
                  fillOpacity={0.45}
                  strokeWidth={1.5}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard title="Physical Risk Severity" suffix="(decoupled from confidence)">
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={severityData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D4CDBD" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#211B12' }} />
                <YAxis tick={{ fontSize: 10, fill: '#5E574B' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#231C17',
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: 4,
                    color: '#F3EDE4',
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="value" fill="#C72D34" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>

        <PanelCard title="Label Provenance" suffix="(gold vs weak vs rule vs abstained)">
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={provenanceData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#D4CDBD" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#211B12' }} />
                <YAxis tick={{ fontSize: 10, fill: '#5E574B' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#231C17',
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: 4,
                    color: '#F3EDE4',
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="value" fill="#6F8756" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </PanelCard>
      </div>
    </main>
  );
}
