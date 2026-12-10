# SEANCE-Fast

A fast, faithful modern Python reimplementation, CLI, and standalone Windows desktop instrument for **SEANCE 1.2.0** (*Sentiment Analysis and Cognition Engine*; Crossley, Kyle, & McNamara, 2017).

- **27.3x faster single-core throughput** (`262.40 docs/s` vs `9.61 docs/s` on 1,000 `pydoc` documents) and **196.2x faster 6-worker streaming ZSTD Parquet throughput** (`1,885.57 docs/s` across 10,000 documents).
- **14.8x to 20.2x smaller outputs** via `float32` ZSTD-compressed Apache Parquet (`2.76–3.76 MB` vs `55.76 MB` uncompressed CSV at 10,000 documents).
- **100% byte-for-byte parity** with original SEANCE 1.2.0 (`filecmp.cmp`) across all 498 lexicon-stage columns in **`1.2.0 Exact`** mode (`--mode legacy`).

## Attribution, Acknowledgments & License

`SEANCE-Fast` is an appreciative derivative work based on **SEANCE 1.2.0**, conceptualized by **Scott A. Crossley**, **Kristopher Kyle**, and **Danielle S. McNamara**, and originally implemented in Python by **Kristopher Kyle** ([github.com/kristopherkyle/SEANCE](https://github.com/kristopherkyle/SEANCE)).

**Thank you:** Thank you to Scott A. Crossley, Kristopher Kyle, and Danielle S. McNamara for creating and openly sharing SEANCE 1.2.0. SEANCE directly supported the author's capstone research, and `SEANCE-Fast` is offered back to the community as an open-source reproducibility and speed companion.

If you use `SEANCE-Fast` in academic research, please cite the original SEANCE article alongside this software/preprint:

> Crossley, S. A., Kyle, K., & McNamara, D. S. (2017). Sentiment analysis and social cognition engine (SEANCE): An automatic tool for sentiment, social cognition, and social order analysis. *Behavior Research Methods*, 49(3), 803–821. https://doi.org/10.3758/s13428-016-0743-z
>
> Pang, P. (2026). Reproducibility, dependency drift, and high-throughput reimplementation of psycholinguistic lexicon tools (SEANCE-Fast). Zenodo preprint: https://doi.org/10.5281/zenodo.25031362

Licensed under **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International), matching SEANCE 1.2.0.

**Important lexicon notice:** Third-party academic dictionaries bundled inside SEANCE 1.2.0 (`data_files/`: ANEW, NRC EmoLex, Harvard General Inquirer, SenticNet, GALC) remain governed by their respective academic/non-commercial terms and are **not redistributed** in this repository or release archive. Place a copy of SEANCE 1.2.0's `data_files/` folder beside `SEANCE_Fast.exe` (or point `--data-dir` / the UI folder picker to it).

---

## Download & Quick Start

### Option A: Windows Desktop App (`SEANCE_Fast.exe`)
1. Download **`SEANCE_Fast_win64.zip`** from the [Releases](https://github.com/chessy795/seance-fast/releases) page and extract it.
2. Copy SEANCE 1.2.0's `data_files/` folder next to `SEANCE_Fast.exe` (auto-detected) or select it inside the **Corpus Studio** control rack, then double-click **`SEANCE_Fast.exe`**.

Everything runs strictly offline on `127.0.0.1` inside a native Edge WebView2 window with zero network egress.

### Option B: Python Package & CLI (Python 3.11+)
```bash
git clone https://github.com/chessy795/seance-fast.git
cd seance-fast
pip install -e .
```

```bash
# Launch the offline desktop instrument or local Web UI
python -X utf8 -m seance_fast.desktop
python -X utf8 -m seance_fast.ui

# Byte-exact SEANCE 1.2.0 Exact parity (--mode legacy) on a folder of .txt files
python -X utf8 -m seance_fast <input_dir> <output.csv> --data-dir <path/to/SEANCE/data_files>

# 6-worker streaming float32 ZSTD Parquet + SHA-256 provenance manifest
python -X utf8 -m seance_fast corpus.parquet out.parquet --data-dir <path/to/data_files> --workers 6 --float32 --manifest out.manifest.json

# Opt-in Revised mode (sentence-bounded negation, fixed SenticNet slicing, unified n't, slice denominator)
python -X utf8 -m seance_fast corpus.parquet out_revised.parquet --data-dir <path/to/data_files> --mode revised --workers 6 --with-coverage --diff-report diff.txt

# Modern norms (AFINN-165 + custom VAD TSV such as Warriner et al., 2013 or NRC-VAD)
python -X utf8 -m seance_fast corpus.parquet out_norms.parquet --data-dir <path/to/data_files> --mode revised --addons afinn --custom-vad warriner_2013_vad.tsv
```

---

## Key Features
- **`1.2.0 Exact` (`--mode legacy`) & Opt-In `Revised` (`--mode revised` / `--mode corrected`):** Reproduces SEANCE 1.2.0 output byte-for-byte across all 8 lexicon families (GALC, EmoLex/NRC, ANEW, SenticNet, VADER, Hu-Liu, Harvard General Inquirer, Lasswell) and `_neg_3` variants (498 columns), while offering a documented opt-in mode fixing SenticNet multiword off-by-one slicing, cross-sentence negation bleed, `n't` clitic asymmetry, and Hu-Liu `_neg_3` slice denominators.
- **Corpus Studio & Scoring Inspector UI:** Side-by-side `1.2.0 Exact` vs `Revised` token-level `_neg_3` window visualizer, plus corpus-level 20-bin index histograms, lexicon coverage audit bars (`%` matched documents + mean hits), APA descriptive tables (`Copy APA CSV`), two-group Welch's *t* / Cohen's *d* / Benjamini–Hochberg FDR *q* comparisons, and vector SVG export.
- **Coverage & Offline Addons:** `--with-coverage` prevents zero-hit sparse texts from masquerading as neutral `0.0` averages; opt-in `--addons afinn,ddr,zeroshot` and `--custom-vad` load local HuggingFace caches strictly with `local_files_only=True`.

## Scope Note (POS Slices & PCA Components C1–C20)
POS-filtered slices (`_nouns`, `_verbs`, `_adjectives`, `_adverbs` plus `_neg_3`) and PCA components (`C1`–`C20`) in SEANCE 1.2.0 rely on its bundled `en_core_web_sm` **spaCy 2.0** model. Because `spacy==2.0.18` binary wheels end at Python 3.7 (`cp37m`) and `spacy==2.3.9` rejects the v2.0.0 model (`W031` / `TypeError`), POS slices and `C1`–`C20` remain intentionally out of scope in Python 3.11+ and are clearly marked in the UI until an isolated modern POS compatibility stage is added.
