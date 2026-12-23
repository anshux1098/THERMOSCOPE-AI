# THERMOSCOPE-AI v2

**Operational & Research-Grade Intelligence for Industrial Fires and Persistent Thermal Sources**

> Built for **SIH 2026 (SIH26162 / NTRO)** — rebuilt from the ground up with an honest geospatial ML pipeline, SQLite WAL storage (PostGIS-ready), FastAPI v2 backend, and a warm-sand cartographic operations workstation.

---

## Architecture Overview

```text
NASA FIRMS (NRT + Archive) ─┐
OSM (Overpass / Cache)      ├─▶ SQLite WAL (ThermalRepository) ─▶ Haversine SpatialIndex (BallTree / Grid)
Mining Polygons / CSV       │         │                                      │
Gas Flaring / Nightfire     │         │                                      ▼
ESA WorldCover GeoTIFFs    ─┘         │                     Causal Spatio-Temporal Features (Parquet)
                                      │                                      │
                                      │                 ┌────────────────────┴────────────────────┐
                                      │                 ▼                                         ▼
                                      │     Tightened Physical Rules              Multi-Model ML Benchmark
                                      │     + Separate Risk Scorer             (LogReg, RF, XGBoost, LightGBM)
                                      │     (Hazard ≠ Confidence)              Spatial Block CV + Temporal Split
                                      │                 │                      Brier / ECE Calibration + SHAP
                                      │                 └────────────────────┬────────────────────┘
                                      │                                      ▼
                                      │                   Provenance-Tracked Fusion Engine
                                      │             (gold_analyst / weak / rule / model / abstained)
                                      │                                      │
                                      ▼                                      ▼
                             FastAPI v2 API ◀────────────────────────────────┘
                                      │  GeoJSON · Pagination · Batch · Review Queue · Geocode Cache
                                      ▼
                   Warm-Sand Cartographic Workstation (React + Vite + MapLibre GL + deck.gl)
```

---

## Repository Structure

```text
THERMOSCOPE-AI/
├── pyproject.toml                   # Installable package, extras (ml, geo, scheduler, dev), ruff/pytest
├── Dockerfile & docker-compose.yml  # Containerized FastAPI v2 runtime
├── .github/workflows/ci.yml         # Backend (ruff + pytest) & Frontend (tsc + vitest + vite build)
├── .env.example                     # Configuration template (copy to .env, never commit secrets)
├── src/thermoscope/
│   ├── core/                        # Pydantic v2 config, structured logging, 7-class taxonomy, India bboxes
│   ├── db/                          # SQLite WAL schema & ThermalRepository (PostGIS-ready)
│   ├── geo/                         # Vectorized Haversine BallTree / exact grid SpatialIndex
│   ├── ingest/                      # Pluggable adapters: firms, osm, mining, flaring, worldcover, bootstrap
│   ├── features/                    # Causal 7d/30d persistence, cluster density, seasonal & spatial features
│   ├── intelligence/                # Tightened rules, decoupled Risk Severity/Priority, provenance fusion
│   ├── ml/                          # Spatial block CV, temporal split, calibration, benchmark, SHAP
│   ├── api/                         # FastAPI v2 app, role-aware X-API-Key auth, cached geocode, scheduler
│   └── cli.py                       # Unified CLI: `thermoscope ingest|features|train|eval|serve`
├── notebooks/                       # Guided ML learning notebooks (01_eda → 05_error_analysis)
├── docs/ml_playbook.md              # Practical ML engineering guide for this dataset
├── frontend/                        # Bundled React 18 + Vite + Tailwind + MapLibre GL + deck.gl console
└── tests/
    ├── fixtures/                    # Small real FIRMS + OSM fixtures for offline tests
    └── v2/                          # Full v2 pytest suite
```

---

## Quickstart

### 1. Backend Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

pip install -e ".[ml,dev]"
cp .env.example .env        # add FIRMS_MAP_KEY for live NASA FIRMS ingestion
```

### 2. Data, Features, Benchmark & API
```bash
# Import local snapshot (or pull live NASA FIRMS with `--live`)
thermoscope ingest bootstrap
thermoscope ingest status

# Build causal spatio-temporal feature snapshot
thermoscope features --out data/parquet/features_v2.parquet

# Run honest spatial-block + temporal CV benchmark (LogReg, RF, XGBoost, LightGBM)
thermoscope train --features data/parquet/features_v2.parquet --artifacts artifacts

# Audit rules, decoupled hazard severity, and analyst review priority
thermoscope eval --features data/parquet/features_v2.parquet

# Start FastAPI v2 (docs at http://127.0.0.1:8000/docs)
thermoscope serve --host 0.0.0.0 --port 8000
```

### 3. Frontend Operations Console
```bash
cd frontend
npm install
npm run dev                 # opens at http://localhost:5173 (proxied to :8000)
```

---

## Key API Endpoints

| Endpoint | Access | Purpose |
|---|---|---|
| `GET /health` | Public | Liveness, spatial backend, loaded detection/site/model counts |
| `GET /api/v1/metadata/taxonomy` | Public | Single source of truth for 7 classes, colors, severities, provenances |
| `GET /api/v1/metadata/benchmarks` | Public | Latest `benchmark_manifest.json` (spatial/temporal CV, Brier, ECE) |
| `GET /api/v1/hotspots` & `/hotspots/geojson` | Public | Filtered, paginated detections and GeoJSON for MapLibre/deck.gl |
| `GET /api/v1/hotspots/{id}` | Public | Full telemetry, persistence, 7-category distances, evidence & reviews |
| `GET /api/v1/stats` | Public | KPI and chart distributions for Analytics mode |
| `GET /api/v1/geocode?q=...` | Public | Server-side SQLite-cached Nominatim place search |
| `POST /api/v1/analysis/single` & `/batch` | Public | On-demand live classification |
| `GET /api/v1/reviews/queue`, `POST /api/v1/reviews`, `GET /api/v1/reviews/export` | Analyst (`X-API-Key`) | Prioritized human triage queue, gold-label persistence & ML export |
| `GET /api/v1/admin/ingestion-runs`, `POST /api/v1/admin/ingest/firms` | Admin (`X-API-Key`) | Ingestion audit logs & on-demand NASA FIRMS poll |

---

## Testing & Verification

```bash
# Backend tests
pytest tests/v2 -v

# Frontend typecheck, unit tests, and production build
cd frontend
npm run typecheck
npm test
npm run build
```

See [docs/ml_playbook.md](docs/ml_playbook.md) and `notebooks/01_eda.ipynb` – `05_error_analysis_and_active_learning.ipynb` for the hands-on ML engineering workflow.