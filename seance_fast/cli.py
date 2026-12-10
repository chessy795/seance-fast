"""Command-line interface for seance_fast."""
from __future__ import annotations

import argparse
import cProfile

from .engine import MAX_WORKERS, process_corpus
from .modern_addons import DEFAULT_DDR_MODEL, DEFAULT_ZEROSHOT_MODEL


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seance_fast",
        description="Fast, faithful modern Python reimplementation of SEANCE 1.2.0 (lexicon families 1-8).",
    )
    p.add_argument("indir", help="Input directory of .txt files OR table file (.csv, .tsv, .parquet, .jsonl)")
    p.add_argument("outfile", help="Output file path (.csv, .csv.gz, or .parquet)")
    p.add_argument("--data-dir", default=None, help="Path to SEANCE data_files directory")
    p.add_argument(
        "--mode",
        choices=["legacy", "corrected", "revised"],
        default="legacy",
        help="Scoring mode: legacy (1.2.0 Exact) or revised/corrected (sentence-bounded & fixed spans)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help=f"Number of worker processes (1..{MAX_WORKERS}, capped at {MAX_WORKERS})",
    )
    p.add_argument(
        "--format",
        choices=["auto", "csv", "csv.gz", "parquet"],
        default="auto",
        help="Output format (auto infers from extension)",
    )
    p.add_argument("--float32", action="store_true", help="Downcast numeric features to float32 in Parquet output")
    p.add_argument("--round", type=int, default=None, help="Round CSV floats to N decimals (opt-in)")
    p.add_argument(
        "--families",
        default=None,
        help="Comma-separated subset of families: galc,emolex,anew,sentic,vader,huliu,gi,lasswell",
    )
    p.add_argument("--no-neg3", action="store_true", help="Omit _neg_3 columns")
    p.add_argument("--with-coverage", action="store_true", help="Include per-family matched token hit counts")
    p.add_argument(
        "--addons",
        default=None,
        help="Comma-separated opt-in modern addons: afinn,ddr,zeroshot (local models only)",
    )
    p.add_argument("--custom-vad", default=None, help="Path to custom TSV VAD lexicon (e.g. Warriner/NRC-VAD)")
    p.add_argument("--ddr-model", default=DEFAULT_DDR_MODEL, help="Local cached SentenceTransformer model ID for DDR")
    p.add_argument("--zeroshot-model", default=DEFAULT_ZEROSHOT_MODEL, help="Local cached NLI model ID for zeroshot")
    p.add_argument("--diff-report", default=None, help="Write legacy-vs-corrected diff summary to path")
    p.add_argument("--manifest", default=None, help="Write JSON provenance manifest to path")
    p.add_argument("--text-col", default=None, help="Text column name when input is a table file")
    p.add_argument("--id-col", default=None, help="ID column name when input is a table file")
    p.add_argument("--profile", default=None, help="Optional cProfile output path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kwargs = dict(
        data_dir=args.data_dir,
        mode=args.mode,
        workers=args.workers,
        fmt=args.format,
        use_float32=args.float32,
        round_digits=args.round,
        families=args.families,
        include_neg3=not args.no_neg3,
        with_coverage=args.with_coverage,
        addons=args.addons,
        custom_vad_path=args.custom_vad,
        ddr_model=args.ddr_model,
        zeroshot_model=args.zeroshot_model,
        text_col=args.text_col,
        id_col=args.id_col,
        diff_report=args.diff_report,
        manifest_path=args.manifest,
    )
    if args.profile:
        prof = cProfile.Profile()
        prof.enable()
        n, dt = process_corpus(args.indir, args.outfile, **kwargs)
        prof.disable()
        prof.dump_stats(args.profile)
    else:
        n, dt = process_corpus(args.indir, args.outfile, **kwargs)
    rate = (n / dt) if dt > 0 else 0.0
    print(f"docs={n} secs={dt:.2f} docs_per_sec={rate:.2f}")
    return 0
