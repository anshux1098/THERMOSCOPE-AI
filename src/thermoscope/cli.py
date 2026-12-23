"""Unified CLI entry point for THERMOSCOPE-AI v2.

Implemented so far:
  - version : Print package version (Phase 0)
  - ingest  : bootstrap | status | firms | osm | mining | flaring | worldcover (Phase 1)

Upcoming:
  - features, train, eval (Phase 2)
  - serve (Phase 3)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from thermoscope import __version__
from thermoscope.core.logging import configure_logging
from thermoscope.db.repository import SqliteRepository


def _default_db_path() -> Path:
    raw = os.getenv("DB_PATH", "data/thermoscope.db")
    p = Path(raw)
    if p.is_absolute():
        return p
    # src/thermoscope/cli.py -> repo root
    root = Path(__file__).resolve().parents[2]
    return root / p


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thermoscope",
        description="THERMOSCOPE-AI v2 — Thermal Hotspot Intelligence CLI",
    )
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print the installed THERMOSCOPE-AI version.")

    ingest = sub.add_parser("ingest", help="Manage ingestion into the SQLite store.")
    ingest_sub = ingest.add_subparsers(dest="ingest_command", required=True)

    p_boot = ingest_sub.add_parser("bootstrap", help="Import existing local v1 snapshot files.")
    p_boot.add_argument("--db", type=Path, default=_default_db_path())

    p_status = ingest_sub.add_parser("status", help="Show SQLite table counts and recent runs.")
    p_status.add_argument("--db", type=Path, default=_default_db_path())

    p_firms = ingest_sub.add_parser("firms", help="Ingest NASA FIRMS CSV archive or live NRT data.")
    p_firms.add_argument("--db", type=Path, default=_default_db_path())
    firms_src = p_firms.add_mutually_exclusive_group(required=True)
    firms_src.add_argument("--csv", type=Path, help="Path to local FIRMS CSV file.")
    firms_src.add_argument("--live", action="store_true", help="Fetch from official NASA FIRMS Area API.")
    p_firms.add_argument("--days", type=int, default=5, help="Days back for --live (1..10).")
    p_firms.add_argument(
        "--datasets",
        default="VIIRS_SNPP_NRT,VIIRS_NOAA20_NRT,VIIRS_NOAA21_NRT",
        help="Comma-separated NASA FIRMS datasets for --live.",
    )

    p_osm = ingest_sub.add_parser("osm", help="Ingest OSM JSON cache or fetch live state from Overpass.")
    p_osm.add_argument("--db", type=Path, default=_default_db_path())
    osm_src = p_osm.add_mutually_exclusive_group(required=True)
    osm_src.add_argument("--file", type=Path, help="Path to OSM JSON file.")
    osm_src.add_argument("--state", type=str, help="Indian state name from core.regions.")

    p_mining = ingest_sub.add_parser("mining", help="Ingest real mining GeoJSON/CSV dataset.")
    p_mining.add_argument("--db", type=Path, default=_default_db_path())
    p_mining.add_argument("--file", type=Path, required=True)

    p_flare = ingest_sub.add_parser("flaring", help="Ingest gas flaring catalog CSV/GeoJSON.")
    p_flare.add_argument("--db", type=Path, default=_default_db_path())
    p_flare.add_argument("--file", type=Path, required=True)

    p_wc = ingest_sub.add_parser("worldcover", help="Register an ESA WorldCover GeoTIFF tile.")
    p_wc.add_argument("--db", type=Path, default=_default_db_path())
    p_wc.add_argument("--tile", type=Path, required=True)
    p_wc.add_argument("--year", type=int, default=2021)
    p_wc.add_argument("--bounds", type=str, default=None, help="Optional min_lon,min_lat,max_lon,max_lat.")

    for name, help_text in (
        ("features", "Build spatio-temporal feature Parquet snapshots (Phase 2)."),
        ("train", "Train and benchmark ML models (Phase 2)."),
        ("eval", "Evaluate calibration, ablations, and SHAP reports (Phase 2)."),
        ("serve", "Run the FastAPI server (Phase 3)."),
    ):
        sub.add_parser(name, help=help_text)

    return parser


def _handle_ingest(args: argparse.Namespace) -> int:
    from thermoscope.ingest.bootstrap import bootstrap_from_local_snapshot
    from thermoscope.ingest.firms import fetch_firms_live, ingest_firms_csv
    from thermoscope.ingest.flaring import ingest_flaring_file
    from thermoscope.ingest.mining import ingest_mining_file
    from thermoscope.ingest.osm import fetch_osm_state, ingest_osm_json
    from thermoscope.ingest.worldcover import register_worldcover_tile

    with SqliteRepository(args.db) as repo:
        cmd = args.ingest_command
        if cmd == "bootstrap":
            result = bootstrap_from_local_snapshot(repo)
        elif cmd == "status":
            result = repo.summary_stats()
        elif cmd == "firms":
            if args.csv:
                result = ingest_firms_csv(args.csv, repo)
            else:
                api_key = os.getenv("FIRMS_MAP_KEY", "")
                datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
                result = fetch_firms_live(api_key, repo, datasets=datasets, days=args.days)
        elif cmd == "osm":
            if args.file:
                result = ingest_osm_json(args.file, repo)
            else:
                result = fetch_osm_state(args.state, repo)
        elif cmd == "mining":
            result = ingest_mining_file(args.file, repo)
        elif cmd == "flaring":
            result = ingest_flaring_file(args.file, repo)
        elif cmd == "worldcover":
            bounds = None
            if args.bounds:
                parts = [float(x.strip()) for x in args.bounds.split(",")]
                if len(parts) != 4:
                    raise ValueError("--bounds must have 4 comma-separated floats")
                bounds = (parts[0], parts[1], parts[2], parts[3])
            tile = register_worldcover_tile(args.tile, repo, year=args.year, bounds=bounds)
            result = {"registered": tile.tile_name, "source": tile.source, "bounds": bounds or [tile.min_lon, tile.min_lat, tile.max_lon, tile.max_lat]}
        else:
            raise ValueError(f"Unknown ingest subcommand: {cmd}")

    print(json.dumps(result, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging(level=args.log_level)

    if args.command == "version":
        print(f"thermoscope-ai {__version__}")
        return 0
    if args.command == "ingest":
        return _handle_ingest(args)

    print(
        f"Command '{args.command}' is registered and will be implemented in an upcoming phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
