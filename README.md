# seance_fast

A fast, faithful modern Python reimplementation of **SEANCE 1.2.0** (Sentiment Analysis and Cognition Engine), reaching **1,096–1,724 docs/s** (114×–179× faster than original SEANCE 1.2.0) while preserving **100% byte-for-byte parity** in `--mode legacy`.

## Attribution & License

This software is a derivative work of **SEANCE 1.2.0**, conceptualized by **Scott A. Crossley**, **Kristopher Kyle**, and **Danielle S. McNamara**, and originally implemented in Python by **Kristopher Kyle** (`github.com/kristopherkyle/SEANCE`).

If you use this tool in academic work, please cite the original SEANCE paper:

> Crossley, S. A., Kyle, K., & McNamara, D. S. (2017). Sentiment analysis and social cognition engine (SEANCE): An automatic tool for sentiment, social cognition, and social order analysis. *Behavior Research Methods*, 49(3), 803–821. doi:10.3758/s13428-016-0743-z

Licensed under **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International), matching SEANCE 1.2.0.

Because upstream lexicon files bundled in SEANCE 1.2.0 (`original/data_files/`: ANEW, NRC EmoLex, Harvard General Inquirer, SenticNet, GALC) carry separate academic or non-commercial research restrictions, `seance_fast` keeps its codebase decoupled from raw lexicon distribution. Point `--data-dir` (or place `original/data_files/` beside this package) to your own copy of SEANCE 1.2.0. Never redistribute private Reddit or TripAdvisor corpora.

## Key Features

- **Legacy mode (default, `--mode legacy`)**: Reproduces SEANCE 1.2.0 output byte-for-byte on the 8 lexicon families (GALC, EmoLex/NRC, ANEW, SenticNet, VADER, Hu-Liu, General Inquirer, Lasswell) across All Words and Negation-Controlled (`_neg_3`) variants (498 columns).
- **Corrected mode (`--mode corrected`, opt-in)**: Fixes SenticNet n-gram off-by-one and end-of-document cascades, sentence-aware negation boundaries, unified `n't` negator handling, Hu-Liu `_neg_3` slice denominator, and RFC 4180 CSV quoting. Supports `--diff-report` to quantify changes against legacy mode.
- **Scale & compact outputs**: Up to 6-worker multiprocessing (`--workers 6`), direct `.csv`/`.tsv`/`.parquet`/`.jsonl` table inputs (`--text-col`, `--id-col`), `--families` subsetting, `--no-neg3`, `--with-coverage`, streaming ZSTD `--format parquet --float32` (20× smaller than CSV), and `--manifest` JSON SHA-256 provenance.
- **Offline editorial Web UI**: Stdlib-served local workbench (`python -X utf8 -m seance_fast.ui`) with live legacy-vs-corrected text inspection, defect attribution, and batch corpus execution (zero network egress).
- **Opt-in modern addons (offline / local-only)**: `--addons afinn,ddr,zeroshot` and `--custom-vad <tsv_path>` (for Warriner et al. 2013 or NRC-VAD v2.1 norms). HuggingFace models load strictly with `local_files_only=True`.

## Scope Note (POS Slices & Components C1–C20)

POS-filtered slices (`_nouns`, `_verbs`, `_adjectives`, `_adverbs` and their `_neg_3` counterparts) and PCA components (`C1`–`C20`) depend on SEANCE's bundled `en_core_web_sm` **spaCy 2.x** model. Because spaCy 2.x is not installed in this Python 3.13 environment, POS slices and C1–C20 are currently out of scope until a dedicated spaCy 2 environment is approved and provisioned.

## Usage

```bash
# Launch offline editorial Web UI (opens http://127.0.0.1:8765/)
python -X utf8 -m seance_fast.ui

# Byte-exact legacy mode on a directory of .txt files
python -X utf8 -m seance_fast <input_dir> <output.csv>

# Multi-core Parquet input -> compact float32 ZSTD Parquet output + manifest
python -X utf8 -m seance_fast corpus.parquet out.parquet --workers 6 --float32 --manifest out.manifest.json

# Corrected mode with coverage counts and legacy-vs-corrected diff report
python -X utf8 -m seance_fast <input_dir> out_corr.csv --mode corrected --workers 6 --with-coverage --diff-report diff.txt

# Subset of families + AFINN + custom VAD lexicon
python -X utf8 -m seance_fast corpus.csv out.parquet --families vader,huliu,anew --no-neg3 --addons afinn --custom-vad warriner.tsv
```
