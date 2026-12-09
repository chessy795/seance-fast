# seance_fast

A fast, faithful modern Python reimplementation of **SEANCE 1.2.0** (Sentiment Analysis and Cognition Engine).

## Attribution & License

This software is a derivative work of **SEANCE 1.2.0**, conceptualized by **Scott A. Crossley**, **Kristopher Kyle**, and **Danielle S. McNamara**, and originally implemented in Python by **Kristopher Kyle** (`github.com/kristopherkyle/SEANCE`).

If you use this tool in academic work, please cite the original SEANCE paper:

> Crossley, S. A., Kyle, K., & McNamara, D. S. (2017). Sentiment analysis and social cognition engine (SEANCE): An automatic tool for sentiment, social cognition, and social order analysis. *Behavior Research Methods*, 49(3), 803–821. doi:10.3758/s13428-016-0743-z

Licensed under **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International), matching SEANCE 1.2.0.

## Modes

- **Legacy mode (default, `--mode legacy`)**: Reproduces SEANCE 1.2.0 output byte-for-byte on the 8 lexicon families (GALC, EmoLex/NRC, ANEW, SenticNet, VADER, Hu-Liu, General Inquirer, Lasswell) across All Words and Negation-Controlled (`_neg_3`) variants (498 columns).
- **Corrected mode (`--mode corrected`, opt-in)**: Fixes documented SEANCE 1.2.0 bugs (SenticNet n-gram off-by-one and stale-word bug, sentence-aware negation window, unified negator list, and RFC 4180 CSV quoting) without altering legacy mode. Supports `--diff-report` to summarize differences against legacy output.

## Scope Note (POS Slices & Components C1–C20)

POS-filtered slices (`_nouns`, `_verbs`, `_adjectives`, `_adverbs` and their `_neg_3` counterparts) and PCA components (`C1`–`C20`) depend on SEANCE's bundled `en_core_web_sm` **spaCy 2.x** model. Because spaCy 2.x is not installed in this Python 3.13 environment, POS slices and C1–C20 are currently out of scope until a dedicated spaCy 2 environment is approved and provisioned.

## Usage

```bash
python -I -X utf8 -m seance_fast <input_dir> <output.csv>
python -I -X utf8 -m seance_fast <input_dir> <output.csv> --mode corrected --diff-report diff.txt
```
