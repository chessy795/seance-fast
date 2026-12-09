"""Command-line interface for seance_fast."""
from __future__ import annotations

import argparse
import cProfile
import os

from .engine import process_directory


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seance_fast",
        description="Fast, faithful modern Python reimplementation of SEANCE 1.2.0 (lexicon families 1-8).",
    )
    p.add_argument("indir", help="Input directory containing .txt documents")
    p.add_argument("outfile", help="Output CSV file path")
    p.add_argument("--data-dir", default=None, help="Path to SEANCE data_files directory")
    p.add_argument(
        "--mode",
        choices=["legacy", "corrected"],
        default="legacy",
        help="Scoring mode: legacy (byte-exact SEANCE 1.2.0) or corrected (opt-in bug fixes)",
    )
    p.add_argument("--profile", default=None, help="Optional cProfile output path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.profile:
        prof = cProfile.Profile()
        prof.enable()
        n, dt = process_directory(args.indir, args.outfile, data_dir=args.data_dir, mode=args.mode)
        prof.disable()
        prof.dump_stats(args.profile)
    else:
        n, dt = process_directory(args.indir, args.outfile, data_dir=args.data_dir, mode=args.mode)
    rate = (n / dt) if dt > 0 else 0.0
    print(f"docs={n} secs={dt:.2f} docs_per_sec={rate:.2f}")
    return 0
