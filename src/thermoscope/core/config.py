"""Application settings for THERMOSCOPE-AI v2 (Pydantic v2).

Key improvements over v1:
- Never mutates ``os.environ`` at import time.
- Never overrides real deployment environment variables with ``.env``.
- Safely parses comma-separated, JSON, or tuple bounding boxes and CORS lists.
- Uses ``@lru_cache`` so settings are loaded once and can be cleared in tests.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_bbox_value(value: Any) -> tuple[float, float, float, float]:
    """Parse a bounding box (min_lon, min_lat, max_lon, max_lat)."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith(("[", "(")):
            items = json.loads(raw.replace("(", "[").replace(")", "]"))
        else:
            items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"Unsupported bbox value: {value!r}")

    if len(items) != 4:
        raise ValueError(f"Expected 4 bbox coordinates (min_lon,min_lat,max_lon,max_lat), got {len(items)}")

    min_lon, min_lat, max_lon, max_lat = (float(x) for x in items)
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(f"Invalid bbox ordering: {(min_lon, min_lat, max_lon, max_lat)}")
    return (min_lon, min_lat, max_lon, max_lat)


def parse_str_list(value: Any) -> list[str]:
    """Parse a comma-separated or JSON-array string list."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [str(v).strip() for v in parsed if str(v).strip()]
        return [part.strip() for part in raw.split(",") if part.strip()]
    raise ValueError(f"Unsupported list value: {value!r}")


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and optional .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment & logging
    environment: str = "development"
    log_level: str = "INFO"
    log_format: str = "text"  # "text" or "json"

    # Storage paths (relative to PROJECT_ROOT unless absolute)
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    db_path: Path = Field(default=PROJECT_ROOT / "data" / "thermoscope.db")
    parquet_dir: Path = Field(default=PROJECT_ROOT / "data" / "parquet")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")

    # NASA FIRMS API
    firms_map_key: str = ""
    firms_datasets: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"]
    )
    firms_default_days: int = Field(default=5, ge=1, le=10)
    india_bbox: Annotated[tuple[float, float, float, float], NoDecode] = (68.0, 6.0, 97.5, 37.5)

    # API & security
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    analyst_api_key: str = ""
    admin_api_key: str = ""

    # Optional scheduled ingestion (APScheduler)
    enable_scheduler: bool = False
    firms_poll_cron: str = "0 */6 * * *"

    # Caching
    geocode_cache_ttl_seconds: int = Field(default=86400 * 7, ge=60)

    @field_validator("india_bbox", mode="before")
    @classmethod
    def _validate_bbox(cls, v: Any) -> tuple[float, float, float, float]:
        return parse_bbox_value(v)

    @field_validator("cors_origins", "firms_datasets", mode="before")
    @classmethod
    def _validate_list(cls, v: Any) -> list[str]:
        return parse_str_list(v)

    @field_validator("log_format")
    @classmethod
    def _validate_log_format(cls, v: str) -> str:
        val = v.strip().lower()
        if val not in ("text", "json"):
            raise ValueError("log_format must be 'text' or 'json'")
        return val

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path.is_absolute() else (PROJECT_ROOT / self.db_path)

    @property
    def resolved_parquet_dir(self) -> Path:
        return self.parquet_dir if self.parquet_dir.is_absolute() else (PROJECT_ROOT / self.parquet_dir)

    @property
    def resolved_artifacts_dir(self) -> Path:
        return (
            self.artifacts_dir if self.artifacts_dir.is_absolute() else (PROJECT_ROOT / self.artifacts_dir)
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear cached settings (useful in tests after monkeypatching env vars)."""
    get_settings.cache_clear()
