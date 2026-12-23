import type {
  BenchmarksResponse,
  DetectionInputPayload,
  GeocodeResponse,
  HealthResponse,
  HotspotGeoJSON,
  HotspotItem,
  HotspotListResponse,
  ReviewSubmitPayload,
  StatsResponse,
  TaxonomyResponse,
} from './types';

export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export interface HotspotQueryParams {
  bbox?: string;
  date_from?: string;
  date_to?: string;
  labels?: string[];
  severities?: string[];
  priorities?: string[];
  provenances?: string[];
  requires_review?: boolean;
  limit?: number;
  offset?: number;
}

function buildQuery(params: HotspotQueryParams): string {
  const qs = new URLSearchParams();
  if (params.bbox) qs.set('bbox', params.bbox);
  if (params.date_from) qs.set('date_from', params.date_from);
  if (params.date_to) qs.set('date_to', params.date_to);
  if (params.labels?.length) qs.set('labels', params.labels.join(','));
  if (params.severities?.length) qs.set('severities', params.severities.join(','));
  if (params.priorities?.length) qs.set('priorities', params.priorities.join(','));
  if (params.provenances?.length) qs.set('provenances', params.provenances.join(','));
  if (params.requires_review !== undefined) qs.set('requires_review', String(params.requires_review));
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  if (params.offset !== undefined) qs.set('offset', String(params.offset));
  const str = qs.toString();
  return str ? `?${str}` : '';
}

async function requestJson<T>(
  path: string,
  options: RequestInit & { apiKey?: string } = {},
): Promise<T> {
  const { apiKey, headers, ...rest } = options;
  const mergedHeaders = new Headers(headers);
  if (!mergedHeaders.has('Content-Type') && rest.body) {
    mergedHeaders.set('Content-Type', 'application/json');
  }
  if (apiKey?.trim()) {
    mergedHeaders.set('X-API-Key', apiKey.trim());
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...rest,
    headers: mergedHeaders,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (typeof errBody?.detail === 'string') detail = errBody.detail;
    } catch {
      /* ignore non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>('/health'),

  taxonomy: () => requestJson<TaxonomyResponse>('/api/v1/metadata/taxonomy'),

  benchmarks: () => requestJson<BenchmarksResponse>('/api/v1/metadata/benchmarks'),

  stats: () => requestJson<StatsResponse>('/api/v1/stats'),

  hotspots: (params: HotspotQueryParams = {}) =>
    requestJson<HotspotListResponse>(`/api/v1/hotspots${buildQuery(params)}`),

  hotspotsGeoJSON: (params: HotspotQueryParams = {}) =>
    requestJson<HotspotGeoJSON>(`/api/v1/hotspots/geojson${buildQuery(params)}`),

  hotspotDetail: (id: number) => requestJson<HotspotItem>(`/api/v1/hotspots/${id}`),

  geocode: (query: string, limit = 5) =>
    requestJson<GeocodeResponse>(
      `/api/v1/geocode?q=${encodeURIComponent(query)}&limit=${limit}`,
    ),

  analyzeBatch: (detections: DetectionInputPayload[]) =>
    requestJson<{ count: number; items: HotspotItem[] }>('/api/v1/analysis/batch', {
      method: 'POST',
      body: JSON.stringify({ detections }),
    }),

  reviewQueue: (apiKey: string, limit = 100, includeReviewed = false) =>
    requestJson<{ count: number; items: HotspotItem[] }>(
      `/api/v1/reviews/queue?limit=${limit}&include_reviewed=${includeReviewed}`,
      { apiKey },
    ),

  submitReview: (payload: ReviewSubmitPayload, apiKey: string) =>
    requestJson<{ review_id: number; detection_id: number; label: string; item: HotspotItem }>(
      '/api/v1/reviews',
      {
        method: 'POST',
        body: JSON.stringify(payload),
        apiKey,
      },
    ),

  exportReviews: (apiKey: string) =>
    requestJson<{ count: number; items: Record<string, unknown>[] }>(
      '/api/v1/reviews/export',
      { apiKey },
    ),
};
