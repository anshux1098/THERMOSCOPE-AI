"""FastAPI v2 application factory for THERMOSCOPE-AI.

Run locally with::

    thermoscope serve --host 0.0.0.0 --port 8000
    # or:
    uvicorn thermoscope.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from thermoscope import __version__
from thermoscope.api.auth import AuthPrincipal, verify_role_key
from thermoscope.api.scheduler import PollingScheduler
from thermoscope.api.schemas import (
    BatchAnalysisRequest,
    DetectionInput,
    FirmsIngestRequest,
    ReviewCreateRequest,
)
from thermoscope.api.service import ThermoscopeService
from thermoscope.core.config import Settings, get_settings
from thermoscope.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _csv_param(value: str | None) -> list[str] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


def _parse_bbox_param(value: str | None) -> tuple[float, float, float, float] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 4:
        raise HTTPException(status_code=400, detail="bbox must be min_lon,min_lat,max_lon,max_lat")
    try:
        min_lon, min_lat, max_lon, max_lat = (float(x) for x in parts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid bbox numbers: {exc}") from exc
    if min_lon >= max_lon or min_lat >= max_lat:
        raise HTTPException(status_code=400, detail="Invalid bbox ordering")
    return (min_lon, min_lat, max_lon, max_lat)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the THERMOSCOPE-AI v2 FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service = ThermoscopeService(
            db_path=cfg.resolved_db_path,
            artifacts_dir=cfg.resolved_artifacts_dir,
            geocode_cache_ttl_s=cfg.geocode_cache_ttl_seconds,
        )
        scheduler = PollingScheduler()
        if cfg.enable_scheduler and cfg.firms_map_key:
            scheduler.start(
                enabled=True,
                cron_expression=cfg.firms_poll_cron,
                job_fn=lambda: service.trigger_firms_ingest(
                    cfg.firms_map_key,
                    datasets=cfg.firms_datasets,
                    days=cfg.firms_default_days,
                ),
            )
        application.state.service = service
        application.state.scheduler = scheduler
        application.state.settings = cfg
        try:
            yield
        finally:
            scheduler.stop()
            service.close()

    app = FastAPI(
        title="THERMOSCOPE-AI v2 API",
        description=(
            "Operational & research-grade thermal-hotspot intelligence backend: "
            "SQLite WAL + spatial index, decoupled risk/confidence/priority, "
            "provenance-tracked decisions, analyst review loop, and cached geocoding."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service(request: Request) -> ThermoscopeService:
        return request.app.state.service

    def require_analyst(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> AuthPrincipal:
        res = verify_role_key(
            x_api_key,
            required_role="analyst",
            analyst_key=cfg.analyst_api_key,
            admin_key=cfg.admin_api_key,
            environment=cfg.environment,
        )
        if not res.allowed or res.principal is None:
            raise HTTPException(status_code=res.status_code, detail=res.detail)
        return res.principal

    def require_admin(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> AuthPrincipal:
        res = verify_role_key(
            x_api_key,
            required_role="admin",
            analyst_key=cfg.analyst_api_key,
            admin_key=cfg.admin_api_key,
            environment=cfg.environment,
        )
        if not res.allowed or res.principal is None:
            raise HTTPException(status_code=res.status_code, detail=res.detail)
        return res.principal

    # ------------------------------------------------------------------
    # Public read-only endpoints
    # ------------------------------------------------------------------
    @app.get("/health", tags=["system"])
    def health(svc: ThermoscopeService = Depends(get_service)) -> dict[str, Any]:
        return svc.health()

    @app.get("/api/v1/metadata/taxonomy", tags=["metadata"])
    def get_taxonomy(svc: ThermoscopeService = Depends(get_service)) -> dict[str, Any]:
        return svc.get_taxonomy()

    @app.get("/api/v1/metadata/benchmarks", tags=["metadata"])
    def get_benchmarks(svc: ThermoscopeService = Depends(get_service)) -> dict[str, Any]:
        return svc.get_benchmarks()

    @app.get("/api/v1/stats", tags=["analytics"])
    def get_stats(svc: ThermoscopeService = Depends(get_service)) -> dict[str, Any]:
        return svc.get_stats()

    @app.get("/api/v1/hotspots", tags=["hotspots"])
    def list_hotspots(
        bbox: str | None = Query(None, description="min_lon,min_lat,max_lon,max_lat"),
        date_from: str | None = Query(None),
        date_to: str | None = Query(None),
        labels: str | None = Query(None, description="Comma-separated canonical class keys"),
        severities: str | None = Query(None, description="Comma-separated risk severities"),
        priorities: str | None = Query(None, description="Comma-separated review priorities"),
        provenances: str | None = Query(None, description="Comma-separated label provenances"),
        requires_review: bool | None = Query(None),
        limit: int = Query(200, ge=1, le=5000),
        offset: int = Query(0, ge=0),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        return svc.list_hotspots(
            bbox=_parse_bbox_param(bbox),
            date_from=date_from,
            date_to=date_to,
            labels=_csv_param(labels),
            severities=_csv_param(severities),
            priorities=_csv_param(priorities),
            provenances=_csv_param(provenances),
            requires_review=requires_review,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/hotspots/geojson", tags=["hotspots"])
    def hotspots_geojson(
        bbox: str | None = Query(None),
        date_from: str | None = Query(None),
        date_to: str | None = Query(None),
        labels: str | None = Query(None),
        severities: str | None = Query(None),
        priorities: str | None = Query(None),
        provenances: str | None = Query(None),
        requires_review: bool | None = Query(None),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        return svc.hotspots_geojson(
            bbox=_parse_bbox_param(bbox),
            date_from=date_from,
            date_to=date_to,
            labels=_csv_param(labels),
            severities=_csv_param(severities),
            priorities=_csv_param(priorities),
            provenances=_csv_param(provenances),
            requires_review=requires_review,
        )

    @app.get("/api/v1/hotspots/{detection_id}", tags=["hotspots"])
    def get_hotspot(
        detection_id: int,
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        item = svc.get_hotspot(detection_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Detection {detection_id} not found")
        return item

    @app.get("/api/v1/geocode", tags=["geo"])
    def geocode(
        q: str = Query(..., min_length=2, max_length=200),
        limit: int = Query(5, ge=1, le=10),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.geocode(q, limit=limit)
        except Exception as exc:
            logger.warning("Geocoding failed for %r: %s", q, exc)
            raise HTTPException(status_code=502, detail="Geocoding upstream unavailable") from exc

    # ------------------------------------------------------------------
    # On-demand analysis (single & batch)
    # ------------------------------------------------------------------
    @app.post("/api/v1/analysis/single", tags=["analysis"])
    def analyze_single(
        body: DetectionInput,
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        return svc.analyze_batch([body.model_dump()])[0]

    @app.post("/api/v1/analysis/batch", tags=["analysis"])
    def analyze_batch(
        body: BatchAnalysisRequest,
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        items = svc.analyze_batch([d.model_dump() for d in body.detections])
        return {"count": len(items), "items": items}

    # ------------------------------------------------------------------
    # Analyst-protected review queue & gold-label loop
    # ------------------------------------------------------------------
    @app.get("/api/v1/reviews/queue", tags=["reviews"])
    def review_queue(
        limit: int = Query(50, ge=1, le=500),
        include_reviewed: bool = Query(False),
        _principal: AuthPrincipal = Depends(require_analyst),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        items = svc.review_queue(limit=limit, include_reviewed=include_reviewed)
        return {"count": len(items), "items": items}

    @app.post("/api/v1/reviews", tags=["reviews"], status_code=201)
    def submit_review(
        body: ReviewCreateRequest,
        _principal: AuthPrincipal = Depends(require_analyst),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        try:
            return svc.submit_review(
                detection_id=body.detection_id,
                reviewer=body.reviewer,
                label=body.label,
                confidence_note=body.confidence_note,
                notes=body.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/reviews/export", tags=["reviews"])
    def export_reviews(
        _principal: AuthPrincipal = Depends(require_analyst),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        items = svc.export_gold_reviews()
        return {"count": len(items), "items": items}

    # ------------------------------------------------------------------
    # Admin-protected ingestion endpoints
    # ------------------------------------------------------------------
    @app.get("/api/v1/admin/ingestion-runs", tags=["admin"])
    def ingestion_runs(
        limit: int = Query(25, ge=1, le=200),
        _principal: AuthPrincipal = Depends(require_admin),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        items = svc.list_ingestion_runs(limit=limit)
        return {"count": len(items), "items": items}

    @app.post("/api/v1/admin/ingest/firms", tags=["admin"])
    def admin_ingest_firms(
        body: FirmsIngestRequest,
        _principal: AuthPrincipal = Depends(require_admin),
        svc: ThermoscopeService = Depends(get_service),
    ) -> dict[str, Any]:
        if not cfg.firms_map_key:
            raise HTTPException(status_code=400, detail="FIRMS_MAP_KEY is not configured.")
        return svc.trigger_firms_ingest(
            cfg.firms_map_key,
            datasets=body.datasets or cfg.firms_datasets,
            days=body.days,
        )

    return app


app = create_app()
