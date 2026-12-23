"""Unified CLI entry point for THERMOSCOPE-AI v2.

Subcommands will be wired incrementally across Phases 1-3:
  - version  : Show package version (Phase 0)
  - ingest   : Fetch/import FIRMS, OSM, mining, flaring, WorldCover data (Phase 1)
  - features : Build spatio-temporal feature snapshots (Phase 2)
  - train    : Train & benchmark models with spatial/temporal CV (Phase 2)
  - eval     : Run evaluation, calibration, ablation & SHAP audit (Phase 2)
  - serve    : Start the FastAPI server (Phase 3)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from thermoscope import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thermoscope",
        description="THERMOSCOPE-AI v2 — Thermal Hotspot Intelligence CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print the installed THERMOSCOPE-AI version.")

    for name, help_text in (
        ("ingest", "Ingest external datasets into SQLite (implemented in Phase 1)."),
        ("features", "Build spatio-temporal feature Parquet snapshots (Phase 2)."),
        ("train", "Train and benchmark ML models (Phase 2)."),
        ("eval", "Evaluate calibration, ablations, and SHAP reports (Phase 2)."),
        ("serve", "Run the FastAPI server (Phase 3)."),
    ):
        sub.add_parser(name, help=help_text)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"thermoscope-ai {__version__}")
        return 0

    print(
        f"Command '{args.command}' is registered and will be implemented in an upcoming phase.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
