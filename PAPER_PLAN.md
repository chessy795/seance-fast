# SEANCE 2.0 Manuscript Plan (Behavior Research Methods and Zenodo Preprint)

## 1. Core Positioning

Eight years after Crossley, Kyle, and McNamara (2017) introduced SEANCE in Behavior Research Methods, domain-general lexical tools remain widely used in psychology, education, and computational social science. A pure speed patch would not meet the methodological bar of Behavior Research Methods. This paper delivers a forensic software audit, a byte-exact legacy engine (`--mode legacy`), a bug-corrected engine (`--mode corrected`), and opt-in modern extensions (`--addons`) validated on public benchmarks.

## 2. Target Venues and Open Artifacts

- **Peer-reviewed journal** Behavior Research Methods (following Crossley et al., 2017)
- **Preprint and archive** Zenodo DOI release paired with the `seance_fast` CC BY-NC-SA 4.0 repository (crediting Crossley, Kyle, and McNamara, 2017)
- **Public corpora only** Pang and Lee (2004) Movie Reviews (2,000 documents), Blitzer et al. (2007) Multi-Domain Amazon Reviews (8,000 documents), and CPython `pydoc_data.topics` microbenchmarks (zero Reddit or TripAdvisor text)

## 3. Empirical Contributions

### Contribution A. Source-Verified Measurement Audit

We verify twelve concrete defects in SEANCE 1.2.0 (`SEANCE_1_2_0.py`, 1,493 lines) and measure their impact on real outputs.
1. SenticNet multiword slices are one token short (`bigram` slices one token and `fivegram` slices four), while end-of-document tokens fall through four cascading branches without refreshing `word`. On 1,000 public `pydoc` documents, fixing this bug changes 98.9% to 99.3% of documents across all ten SenticNet indices.
2. Negation control strips sentence-ending punctuation before applying the four-token window, dropping tokens across sentence boundaries and changing ~25% of documents on `_neg_3` columns.
3. Hu-Liu normalized counts (`hu_liu_pos_nwords` and `hu_liu_neg_nwords`) divide `_neg_3` and POS slices by raw document `nwords`, changing 81.2% to 86.2% of documents when corrected to slice length.
4. Adverb POS filtering checks `RB` only (omitting `RBR`, `RBS`, and `WRB`), negator lists omit `n't` outside POS mode, and unquoted CSV serialization breaks when filenames contain commas.

### Contribution B. Dual-Mode Reproducibility and Scale

- **Byte-exact legacy mode** passes `filecmp.cmp` against SEANCE 1.2.0 on 200 and 1,000 documents across all 498 lexicon-stage columns.
- **Single-core algorithmic speedup** eliminates list scans (Hu-Liu `frozenset`), repeated category passes (GI/NRC/Lasswell inverted index), 5x SenticNet walks, 558k regex scans (GALC prefix trie), and per-document VADER lexicon reloads, rising from 9.61 docs/s to 262.40 docs/s on 1,000 documents (27.3x).
- **Parallel table I/O** reaches 1,096.94 docs/s on `.txt` directories and 1,724.45 docs/s on Parquet tables with 6 workers (179x over original SEANCE 1.2.0), while ZSTD `float32` Parquet shrinks 10,000-document output from 58.47 MB to 2.89 MB (20.2x smaller).
- **Vacuously-true guards** (`--with-coverage`) report matched hit counts alongside averages so zero-hit documents are never misread as neutral sentiment.

### Contribution C. Replication and 2026 Extensions

- **Direct replication of Crossley et al. (2017)** evaluates classification accuracy, Cohen's kappa, and top DFA predictors on Pang and Lee (2004) and Blitzer et al. (2007) comparing original `legacy` mode against `corrected` mode.
- **Fulfilling the 2017 future-work roadmap** adds `--custom-vad` support for Warriner et al. (2013) (13,915 lemmas) and NRC-VAD v2.1 alongside AFINN-165 (`--addons afinn`).
- **Continuous and neural baselines** integrate Distributed Dictionary Representations (Garten et al., 2018) via local `all-MiniLM-L6-v2` embeddings and `ModernBERT-base-zeroshot-v2.0` NLI classification, evaluated using group/date-safe splits and probability calibration patterns adapted from `predictive-ultra` and `sentiscape-ultra` (excluding unsourced mental-health screening claims).
- **Role of `corpus-ultra` and `topic-ultra`** stays modular. `corpus-ultra` provides optional document-length and lexical-diversity covariates (`MTLD`, `MATTR`) for sensitivity checks and anchors the separate slim CorpusTopicLab workbench paper. `topic-ultra` joins downstream onto `seance_fast` Parquet outputs for topic-by-sentiment modeling.

## 4. Planned Paper Outline (8 Sections)

1. **Introduction** Why lexicon transparency and domain-general psycholinguistic features still matter alongside LLMs, and why silent software rot threatens reproducibility.
2. **Forensic Audit of SEANCE 1.2.0** Code-verified bug taxonomy, denominator discrepancies, and runtime bottlenecks.
3. **Architecture of `seance_fast`** Dual legacy/corrected design, algorithmic replacements, Parquet I/O, and byte-exact verification protocol.
4. **Performance Benchmarks** Single-core and 6-worker throughput at 200, 1,000, and 10,000 documents plus disk footprint ablation.
5. **Impact of Bugs on Behavioral Scores** Legacy vs corrected sensitivity analysis on `pydoc`, Movie Reviews, and Multi-Domain Amazon Reviews.
6. **Modern Extensions** Warriner/NRC-VAD coverage gains, DDR continuous dictionary scores, and ModernBERT zero-shot comparison.
7. **POS Tagging and Component Replication Plan** Legacy `spaCy` 2.x verification boundary, `nlp.pipe` batching, and `RBR`/`RBS`/dependency negation comparison.
8. **Availability, Licensing, and Ethics** CC BY-NC-SA 4.0 attribution, offline zero-egress execution, and public benchmark reproducibility package on Zenodo.
