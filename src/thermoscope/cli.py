"""Unified CLI entry point for THERMOSCOPE-AI v2.

Implemented so far:
  - version  : Print package version (Phase 0)
  - ingest   : bootstrap | status | firms | osm | mining | flaring | worldcover (Phase 1)
  - features : Build causal spatio-temporal feature snapshots from SQLite (Phase 2)
  - train    : Run multi-model benchmark with spatial/temporal CV (Phase 2)
  - eval     : Audit tightened rules, separate risk severity, and review priority (Phase 2)

Upcoming:
  - serve    : Run the FastAPI v2 server (Phase 3)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from thermoscope import __version__
from thermoscope.core.logging import configure_logging
from thermoscope.db.repository import SqliteRepository


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_db_path() -> Path:
    raw = os.getenv("DB_PATH", "data/thermoscope.db")
    p = Path(raw)
    return p if p.is_absolute() else _repo_root() / p


def _default_features_path() -> Path:
    return _repo_root() / "data" / "parquet" / "features_v2.parquet"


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

    # Phase 2 commands
    p_feat = sub.add_parser("features", help="Build causal spatio-temporal feature snapshot.")
    p_feat.add_argument("--db", type=Path, default=_default_db_path())
    p_feat.add_argument("--out", type=Path, default=_default_features_path())
    p_feat.add_argument("--max-radius-m", type=float, default=20_000.0)
    p_feat.add_argument("--include-synthetic", action="store_true")

    p_train = sub.add_parser("train", help="Train and benchmark ML models (spatial + temporal CV).")
    p_train.add_argument("--features", type=Path, default=_default_features_path())
    p_train.add_argument("--artifacts", type=Path, default=_repo_root() / "artifacts")
    p_train.add_argument("--models", default="logreg,rf,xgb,lgbm")
    p_train.add_argument("--feature-set", default="thermal_spatial_persistence")
    p_train.add_argument("--folds", type=int, default=5)
    p_train.add_argument("--block-deg", type=float, default=0.5)

    p_eval = sub.add_parser("eval", help="Audit tightened rules, risk severity, and review priorities.")
    p_eval.add_argument("--features", type=Path, required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI v2 server.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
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
            result = {
                "registered": tile.tile_name,
                "source": tile.source,
                "bounds": [tile.min_lon, tile.min_lat, tile.max_lon, tile.max_lat],
            }
        else:
            raise ValueError(f"Unknown ingest subcommand: {cmd}")

    print(json.dumps(result, indent=2))
    return 0


def _handle_features(args: argparse.Namespace) -> int:
    from thermoscope.features.builder import build_features_from_repo

    with SqliteRepository(args.db) as repo:
        rows, written = build_features_from_repo(
            repo,
            output_path=args.out,
            include_synthetic=args.include_synthetic,
            max_radius_m=args.max_radius_m,
        )
    print(json.dumps({"rows": len(rows), "output_path": str(written)}, indent=2))
    return 0


def _handle_train(args: argparse.Namespace) -> int:
    from thermoscope.ml.benchmark import run_benchmark

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    manifest = run_benchmark(
        args.features,
        artifacts_dir=args.artifacts,
        model_names=models,
        feature_set=args.feature_set,
        n_folds=args.folds,
        block_deg=args.block_deg,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _handle_eval(args: argparse.Namespace) -> int:
    from thermoscope.intelligence.fusion import fuse_decision
    from thermoscope.ml.benchmark import load_feature_rows

    rows = load_feature_rows(args.features)
    label_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    tie_count = 0

    for row in rows:
        d = fuse_decision(dict(row))
        label_counts[d.final_label] += 1
        severity_counts[d.risk.severity.value] += 1
        priority_counts[d.risk.review_priority.value] += 1
        status_counts[d.decision_status.value] += 1
        if d.rule_consensus.tie_detected:
            tie_count += 1

    print(
        json.dumps(
            {
                "n_rows": len(rows),
                "labels": dict(label_counts.most_common()),
                "decision_status": dict(status_counts.most_common()),
                "risk_severity": dict(severity_counts.most_common()),
                "review_priority": dict(priority_counts.most_common()),
                "rule_ties_abstained": tie_count,
            },
            indent=2,
        )
    )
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
    if args.command == "features":
        return _handle_features(args)
    if args.command == "train":
        return _handle_train(args)
    if args.command == "eval":
        return _handle_eval(args)
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "thermoscope.api.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    print(
        f"Command '{args.command}' is registered and will be implemented in an upcoming phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
