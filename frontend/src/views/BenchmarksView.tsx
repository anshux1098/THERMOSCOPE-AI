import { useState } from 'react';
import { AlertTriangle, BookOpen, Gauge } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { BenchmarksResponse, ModelBenchmarkEntry, TaxonomyResponse } from '../api/types';
import { DataTable, type ColumnDef } from '../components/ui/DataTable';
import { EmptyState, KpiCell, PanelCard, StatusChip } from '../components/ui/primitives';

interface ModelRow {
  name: string;
  entry: ModelBenchmarkEntry;
}

const NOTEBOOKS = [
  { file: '01_eda.ipynb', topic: 'Raw FIRMS distributions, missingness, day/night & spatial audit' },
  { file: '02_spatial_and_temporal_features.ipynb', topic: 'Causal 7d/30d persistence & 999 km sentinel validation' },
  { file: '03_baselines_and_honest_cv.ipynb', topic: 'Spatial Block CV vs Temporal Split across LogReg / RF / XGB / LGBM' },
  { file: '04_tuning_calibration_and_shap.ipynb', topic: 'Brier score, ECE reliability bins & SHAP global explainability' },
  { file: '05_error_analysis_and_active_learning.ipynb', topic: 'Prioritizing high-value detections for human gold labeling' },
];

/** Benchmarks & SHAP mode: Left 60% comparison table + Right 40% feature/class support & playbook. */
export function BenchmarksView({
  benchmarks,
  taxonomy,
}: {
  benchmarks?: BenchmarksResponse;
  taxonomy?: TaxonomyResponse;
}) {
  const [selectedModel, setSelectedModel] = useState<string | null>(null);
  const manifest = benchmarks?.manifest ?? null;

  const modelRows: ModelRow[] = manifest
    ? Object.entries(manifest.models).map(([name, entry]) => ({ name, entry }))
    : [];

  const activeModel = selectedModel ?? manifest?.best_model ?? modelRows[0]?.name ?? null;

  const columns: ColumnDef<ModelRow>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => (
        <span className="font-semibold text-ink uppercase">
          {r.name}{' '}
          {manifest?.best_model === r.name && <StatusChip label="best" tone="success" />}
        </span>
      ),
    },
    {
      key: 'status',
      header: 'Status',
      render: (r) => (
        <StatusChip
          label={r.entry.status}
          tone={r.entry.status === 'ok' ? 'success' : 'neutral'}
        />
      ),
    },
    {
      key: 'spatial_f1',
      header: 'Spatial CV Macro F1',
      align: 'right',
      render: (r) =>
        r.entry.spatial_cv_macro_f1_mean !== undefined && r.entry.spatial_cv_macro_f1_mean !== null
          ? `${r.entry.spatial_cv_macro_f1_mean.toFixed(4)} ± ${(r.entry.spatial_cv_macro_f1_std ?? 0).toFixed(3)}`
          : '—',
    },
    {
      key: 'temporal_f1',
      header: 'Temporal F1',
      align: 'right',
      render: (r) =>
        r.entry.temporal_split?.macro_f1 !== undefined
          ? r.entry.temporal_split.macro_f1.toFixed(4)
          : '—',
    },
    {
      key: 'brier',
      header: 'Brier',
      align: 'right',
      render: (r) =>
        r.entry.brier_score !== undefined && r.entry.brier_score !== null
          ? r.entry.brier_score.toFixed(4)
          : '—',
    },
    {
      key: 'ece',
      header: 'ECE',
      align: 'right',
      render: (r) =>
        r.entry.ece !== undefined && r.entry.ece !== null ? r.entry.ece.toFixed(4) : '—',
    },
  ];

  const classSupportData = manifest
    ? Object.entries(manifest.class_counts).map(([name, count]) => ({ name, count }))
    : [];

  return (
    <main
      style={{ gridArea: 'body' }}
      className="bg-canvas p-3 overflow-y-auto space-y-3 mode-fade"
    >
      {!manifest ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <EmptyState
            icon={<Gauge className="size-4" />}
            title="No benchmark manifest trained yet"
            hint="Run `thermoscope features` then `thermoscope train --features data/parquet/features_v2.parquet` to populate spatial/temporal CV, Brier/ECE calibration, and SHAP benchmarks."
          />

          <PanelCard title="Hands-On ML Engineering Notebooks" suffix="(notebooks/01–05)">
            <ul className="divide-y divide-line-subtle text-label">
              {NOTEBOOKS.map((nb) => (
                <li key={nb.file} className="py-1.5 flex items-baseline justify-between gap-2">
                  <span className="font-mono text-ink font-medium">{nb.file}</span>
                  <span className="text-ink-2 text-right">{nb.topic}</span>
                </li>
              ))}
            </ul>
          </PanelCard>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
            <KpiCell label="Best Model" value={manifest.best_model ?? 'none'} unit={manifest.feature_set} />
            <KpiCell label="Label Source" value={manifest.label_source} unit={`${manifest.n_rows} rows`} />
            <KpiCell label="Feature Count" value={manifest.feature_count} unit="causal v2 schema" />
            <KpiCell label="Git SHA" value={manifest.git_sha} unit={manifest.created_at.slice(0, 10)} />
          </div>

          {/* 60% / 40% Split per PDF Section 9 */}
          <div className="grid grid-cols-1 lg:grid-cols-[3fr_2fr] gap-3">
            <div className="space-y-3">
              <PanelCard title="Model Comparison" suffix="(click a row to inspect)">
                <DataTable
                  columns={columns}
                  rows={modelRows}
                  rowKey={(r) => r.name}
                  selectedKey={activeModel}
                  onRowClick={(r) => setSelectedModel(r.name)}
                />
              </PanelCard>

              {manifest.coverage_warnings.length > 0 && (
                <PanelCard title="Honest Coverage Warnings">
                  <ul className="space-y-1 text-label text-warning">
                    {manifest.coverage_warnings.map((w, i) => (
                      <li key={i} className="flex items-start gap-1.5">
                        <AlertTriangle className="size-3.5 mt-0.5 shrink-0" />
                        <span>{w}</span>
                      </li>
                    ))}
                  </ul>
                </PanelCard>
              )}
            </div>

            <div className="space-y-3">
              <PanelCard title="Training Class Support" suffix={`(${activeModel ?? 'manifest'})`}>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={classSupportData} layout="vertical" margin={{ left: 24, right: 12 }}>
                      <CartesianGrid horizontal={false} stroke="#D4CDBD" />
                      <XAxis type="number" tick={{ fontSize: 10, fill: '#5E574B' }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={120}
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
                      <Bar dataKey="count" fill="#BC4A2B" radius={[0, 3, 3, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </PanelCard>

              <PanelCard
                title="ML Playbook & Notebooks"
                action={<BookOpen className="size-3.5 text-ink-muted" />}
              >
                <ul className="divide-y divide-line-subtle text-micro">
                  {NOTEBOOKS.map((nb) => (
                    <li key={nb.file} className="py-1 flex justify-between gap-2">
                      <span className="font-mono text-ink">{nb.file}</span>
                      <span className="text-ink-muted truncate">{nb.topic}</span>
                    </li>
                  ))}
                </ul>
              </PanelCard>
            </div>
          </div>
        </>
      )}

      {taxonomy && (
        <PanelCard title="Canonical 7-Class Taxonomy" suffix={`v${taxonomy.version} (live from API)`}>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2">
            {taxonomy.classes.map((c) => (
              <div key={c.key} className="bg-raised border border-line rounded p-2">
                <div className="flex items-center gap-1.5 text-body font-semibold text-ink">
                  <span
                    className="size-2.5 rounded-pill shrink-0"
                    style={{ backgroundColor: c.color_hex }}
                  />
                  <span>{c.display_name}</span>
                </div>
                <p className="text-micro text-ink-2 mt-1">{c.description}</p>
              </div>
            ))}
          </div>
        </PanelCard>
      )}
    </main>
  );
}
