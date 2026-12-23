export type CanonicalLabel =
  | 'industrial_fire'
  | 'gas_flare'
  | 'mining_activity'
  | 'agricultural_burn'
  | 'forest_natural_fire'
  | 'industrial_process_heat'
  | 'unclassified';

export type RiskSeverity = 'critical' | 'high' | 'medium' | 'low' | 'unknown';
export type ReviewPriority = 'p1_urgent' | 'p2_high' | 'p3_normal' | 'p4_low';
export type DecisionStatus = 'confirmed' | 'probable' | 'needs_review' | 'uncertain';
export type LabelProvenance =
  | 'gold_analyst'
  | 'gold_catalog'
  | 'weak_supervision'
  | 'rule_baseline'
  | 'model_prediction'
  | 'abstained';

export interface ClassSpec {
  key: CanonicalLabel;
  display_name: string;
  short_label: string;
  color_hex: string;
  description: string;
  is_persistent_candidate: boolean;
  default_severity: RiskSeverity;
}

export interface TaxonomyResponse {
  version: string;
  classes: ClassSpec[];
  osm_categories: string[];
  provenance_values: LabelProvenance[];
  severity_values: RiskSeverity[];
  review_priority_values: ReviewPriority[];
  decision_status_values: DecisionStatus[];
  sentinel_distance_m: number;
  sentinel_distance_km: number;
}

export interface SpatialCategoryContext {
  distance_m: number | null;
  count_2km: number;
  count_5km: number;
  source: string;
}

export interface PersistenceSummary {
  count_7d: number;
  count_30d: number;
  active_days_30d: number;
  night_ratio_30d: number;
  frp_mean_30d: number;
  frp_max_30d: number;
  cluster_count_2km_1d: number;
}

export interface RiskSummary {
  hazard_score: number;
  severity: RiskSeverity;
  review_priority: ReviewPriority;
  factors: string[];
}

export interface RuleEngineSummary {
  label: CanonicalLabel;
  active_votes: number;
  total_rules: number;
  tie_detected: boolean;
  active_rules: Record<string, string>;
  vote_counts: Record<string, number>;
}

export interface ModelEngineSummary {
  label: CanonicalLabel;
  probability: number;
  probabilities: Record<string, number>;
  trained_on_gold: boolean;
}

export interface ClassificationDetail {
  final_label: CanonicalLabel;
  display_name: string;
  color_hex: string;
  decision_status: DecisionStatus;
  label_provenance: LabelProvenance;
  classification_confidence: number | null;
  conflict: boolean;
  requires_human_review: boolean;
  review_reason: string | null;
  risk: RiskSummary;
  rule_engine: RuleEngineSummary;
  model_engine: ModelEngineSummary | null;
  explanation: string[];
}

export interface AnalystReview {
  id: number;
  detection_id: number;
  reviewer: string;
  label: CanonicalLabel;
  confidence_note: string | null;
  notes: string | null;
  reviewed_at: string;
}

export interface HotspotItem {
  id: number;
  latitude: number;
  longitude: number;
  acq_date: string;
  acq_time: string;
  satellite: string;
  daynight: 'D' | 'N' | null;
  confidence: 'high' | 'nominal' | 'low';
  frp: number | null;
  bright_ti4: number | null;
  bright_ti5: number | null;
  delta_t: number | null;
  worldcover_label: string;
  persistence: PersistenceSummary;
  spatial_context: Record<string, SpatialCategoryContext>;
  classification: ClassificationDetail;
  reviews?: AnalystReview[];
}

export interface HotspotListResponse {
  total: number;
  limit: number;
  offset: number;
  items: HotspotItem[];
}

export interface HotspotFeatureProperties {
  id: number;
  label: CanonicalLabel;
  display_name: string;
  color_hex: string;
  decision_status: DecisionStatus;
  label_provenance: LabelProvenance;
  confidence: number | null;
  severity: RiskSeverity;
  hazard_score: number;
  review_priority: ReviewPriority;
  requires_human_review: boolean;
  conflict: boolean;
  frp: number | null;
  bright_ti4: number | null;
  acq_date: string;
  acq_time: string;
  daynight: 'D' | 'N' | null;
  satellite: string;
}

export interface HotspotGeoJSON {
  type: 'FeatureCollection';
  total: number;
  features: {
    type: 'Feature';
    id: number;
    geometry: { type: 'Point'; coordinates: [number, number] };
    properties: HotspotFeatureProperties;
  }[];
}

export interface StatsResponse {
  total_detections: number;
  needs_review: number;
  conflicts: number;
  by_label: Record<string, number>;
  by_severity: Record<string, number>;
  by_priority: Record<string, number>;
  by_provenance: Record<string, number>;
  by_date: Record<string, number>;
  db_summary: {
    detections: {
      total: number;
      min_date: string | null;
      max_date: string | null;
      unique_days: number;
      unique_satellites: number;
    };
    sites: {
      real_total: number;
      synthetic_total: number;
      by_category: Record<string, { real: number; synthetic: number }>;
    };
    analyst_reviews: number;
  };
}

export interface ModelBenchmarkEntry {
  status: 'ok' | 'skipped';
  reason?: string;
  spatial_cv_folds_completed?: number;
  spatial_cv_accuracy_mean?: number | null;
  spatial_cv_macro_f1_mean?: number | null;
  spatial_cv_macro_f1_std?: number | null;
  temporal_split?: {
    status: string;
    cutoff_date?: string;
    n_train?: number;
    n_test?: number;
    accuracy?: number;
    macro_f1?: number;
  };
  brier_score?: number | null;
  ece?: number | null;
}

export interface BenchmarkManifest {
  created_at: string;
  git_sha: string;
  feature_set: string;
  feature_count: number;
  features: string[];
  label_source: string;
  n_rows: number;
  classes: string[];
  class_counts: Record<string, number>;
  coverage_warnings: string[];
  best_model: string | null;
  models: Record<string, ModelBenchmarkEntry>;
}

export interface BenchmarksResponse {
  status: 'ok' | 'not_trained';
  message?: string;
  manifest: BenchmarkManifest | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  spatial_backend: string;
  detections_loaded: number;
  sites_loaded: number;
  model_loaded: string | null;
}

export interface GeocodeResult {
  display_name: string;
  lat: string;
  lon: string;
  type?: string;
}

export interface GeocodeResponse {
  query: string;
  cached: boolean;
  results: GeocodeResult[];
}

export interface DetectionInputPayload {
  latitude: number;
  longitude: number;
  frp: number;
  bright_ti4: number;
  bright_ti5?: number | null;
  acq_date: string;
  acq_time?: string;
  satellite?: string;
  daynight?: 'D' | 'N' | null;
  confidence?: 'high' | 'nominal' | 'low';
}

export interface ReviewSubmitPayload {
  detection_id: number;
  reviewer: string;
  label: CanonicalLabel;
  confidence_note?: string | null;
  notes?: string | null;
}
