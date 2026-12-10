"""Core SEANCE 1.2.0 lexicon scoring engine."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from . import __version__
from .io_utils import (
    infer_output_format,
    iter_input_paths,
    load_table_docs,
    sha256_file,
    write_csv_rows,
    write_parquet_rows,
)
from .lexicons import (
    ALL_LISTDICT_KEYS,
    GALC_KEYS,
    GI_KEYS,
    GI_SLICE,
    LASSWELL_KEYS,
    LASSWELL_SLICE,
    NRC_KEYS,
    NRC_SLICE,
    LexiconBundle,
    load_lexicons,
)
from .modern_addons import (
    DEFAULT_DDR_MODEL,
    DEFAULT_ZEROSHOT_MODEL,
    ModernAddonsRunner,
    addon_headers,
    load_custom_vad,
    normalize_addons,
)
from .vader_legacy import SentimentIntensityAnalyzer

MAX_WORKERS = 6
DEFAULT_FAMILIES = ("galc", "emolex", "anew", "sentic", "vader", "huliu", "gi", "lasswell")
_FAMILY_ALIASES = {
    "galc": "galc",
    "emolex": "emolex",
    "nrc": "emolex",
    "anew": "anew",
    "sentic": "sentic",
    "senticnet": "sentic",
    "vader": "vader",
    "huliu": "huliu",
    "hu-liu": "huliu",
    "hu_liu": "huliu",
    "lu_hui": "huliu",
    "gi": "gi",
    "lasswell": "lasswell",
}

PUNCTUATION = frozenset((".", "!", "?", ",", ":", ";", "'", '"'))

NEG_LIST = [
    "aint", "arent", "cannot", "cant", "couldnt", "darent", "didnt", "doesnt",
    "ain't", "aren't", "can't", "couldn't", "daren't", "didn't", "doesn't",
    "dont", "hadnt", "hasnt", "havent", "isnt", "mightnt", "mustnt", "neither",
    "don't", "hadn't", "hasn't", "haven't", "isn't", "mightn't", "mustn't",
    "neednt", "needn't", "never", "none", "nope", "nor", "not", "nothing", "nowhere",
    "oughtnt", "shant", "shouldnt", "uhuh", "wasnt", "werent",
    "oughtn't", "shan't", "shouldn't", "uh-uh", "wasn't", "weren't",
    "without", "wont", "wouldnt", "won't", "wouldn't", "rarely", "seldom", "despite",
]
NEG_SET = frozenset(NEG_LIST)
NEG_SET_CORRECTED = NEG_SET | frozenset({"n't"})
_SENTENCE_END_STRIP = "\"'”’)]}"
_SENTENCE_END_CHARS = (".", "!", "?")
_WORD_RE = re.compile(r"\w+")
_WEIRD_RE_CASE_CHARS = ("\u0130", "\u017f", "\u212a")


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0
    return numerator / denominator


def proportion(numerator: float, denominator: float) -> float:
    if denominator == 0 and numerator == 0:
        return 0
    if denominator == 0:
        return 1
    return numerator / denominator


def normalize_families(families: Sequence[str] | str | None) -> tuple[str, ...]:
    if families is None:
        return DEFAULT_FAMILIES
    if isinstance(families, str):
        raw = [x.strip().lower() for x in families.split(",") if x.strip()]
    else:
        raw = [str(x).strip().lower() for x in families if str(x).strip()]
    if not raw:
        raise ValueError("At least one family must be selected.")
    chosen: set[str] = set()
    for item in raw:
        canon = _FAMILY_ALIASES.get(item)
        if canon is None:
            raise ValueError(f"Unknown SEANCE family '{item}'. Valid: {DEFAULT_FAMILIES}")
        chosen.add(canon)
    return tuple(f for f in DEFAULT_FAMILIES if f in chosen)


def build_header(
    families: Sequence[str] | None = None,
    include_neg3: bool = True,
    with_coverage: bool = False,
) -> list[str]:
    fams = set(normalize_families(families))
    header = ["filename", "nwords"]
    variants = ("", "_neg_3") if include_neg3 else ("",)
    for pos in variants:
        if "galc" in fams:
            header.extend(k + pos for k in GALC_KEYS)
        if "emolex" in fams:
            header.extend(k.replace("NRC", "EmoLex") + pos for k in NRC_KEYS)
        if "anew" in fams:
            header.extend([
                "Valence" + pos, "Valence_nwords" + pos,
                "Arousal" + pos, "Arousal_nwords" + pos,
                "Dominance" + pos, "Dominance_nwords" + pos,
            ])
        if "sentic" in fams:
            header.extend([
                "pleasantness" + pos, "attention" + pos, "sensitivity" + pos,
                "aptitude" + pos, "polarity" + pos,
            ])
        if "vader" in fams and pos == "":
            header.extend(["vader_negative", "vader_neutral", "vader_positive", "vader_compound"])
        if "huliu" in fams:
            header.extend([
                "hu_liu_pos_perc" + pos, "hu_liu_neg_perc" + pos,
                "hu_liu_pos_nwords" + pos, "hu_liu_neg_nwords" + pos,
                "hu_liu_prop" + pos,
            ])
        if "gi" in fams:
            header.extend(k + pos for k in GI_KEYS)
        if "lasswell" in fams:
            header.extend(k + pos for k in LASSWELL_KEYS)
        if with_coverage:
            if "galc" in fams:
                header.append("galc_hits" + pos)
            if fams & {"emolex", "gi", "lasswell"}:
                header.append("listdict_hits" + pos)
            if "anew" in fams:
                header.append("anew_hits" + pos)
            if "sentic" in fams:
                header.append("sentic_hits" + pos)
            if "huliu" in fams:
                header.append("hu_liu_hits" + pos)
    return header


def build_legacy_header() -> list[str]:
    return build_header(DEFAULT_FAMILIES, include_neg3=True)


def _tokenize_legacy(raw_text: str) -> tuple[str, int, list[str], list[str]]:
    text = raw_text.replace("‘", "'").replace("’", "'")
    nwords = len(text.split())

    pre_text = raw_text.lower().split()
    text_2: list[str] = []
    punc = PUNCTUATION
    for word in pre_text:
        lw = len(word)
        if lw < 1:
            continue
        if lw == 1 and word in punc:
            continue
        if word[-1] in punc:
            word = word[:-1]
        if word[0] in punc:
            word = word[1:]
        text_2.append(word)

    neg_3_text: list[str] = []
    neg_set = NEG_SET
    cooldown = 0
    for item in text_2:
        if item in neg_set:
            cooldown = 4
        if cooldown > 0:
            cooldown -= 1
            continue
        neg_3_text.append(item)

    return text, nwords, text_2, neg_3_text


def _tokenize_corrected(raw_text: str) -> tuple[str, int, list[str], list[str]]:
    text = raw_text.replace("‘", "'").replace("’", "'")
    nwords = len(text.split())

    text_2: list[str] = []
    neg_3_text: list[str] = []
    punc = PUNCTUATION
    neg_set = NEG_SET_CORRECTED

    for para in raw_text.lower().split("\n\n"):
        cooldown = 0
        for raw_tok in para.split():
            if len(raw_tok) < 1:
                continue
            ends_sent = raw_tok.rstrip(_SENTENCE_END_STRIP).endswith(_SENTENCE_END_CHARS)
            if len(raw_tok) == 1 and raw_tok in punc:
                if ends_sent:
                    cooldown = 0
                continue
            word = raw_tok
            if word[-1] in punc:
                word = word[:-1]
            if word and word[0] in punc:
                word = word[1:]
            text_2.append(word)
            if word in neg_set or word.endswith("n't"):
                cooldown = 4
            if cooldown > 0:
                cooldown -= 1
            else:
                neg_3_text.append(word)
            if ends_sent:
                cooldown = 0

    return text, nwords, text_2, neg_3_text


class SeanceEngine:
    def __init__(
        self,
        lexicons: LexiconBundle,
        mode: str = "legacy",
        families: Sequence[str] | str | None = None,
        include_neg3: bool = True,
        with_coverage: bool = False,
        addons: Sequence[str] | str | None = None,
        custom_vad_path: str | os.PathLike[str] | None = None,
        ddr_model: str = DEFAULT_DDR_MODEL,
        zeroshot_model: str = DEFAULT_ZEROSHOT_MODEL,
    ) -> None:
        if mode == "revised":
            mode = "corrected"
        if mode not in ("legacy", "corrected"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.lex = lexicons
        self.mode = mode
        self.families = normalize_families(families)
        self._family_set = frozenset(self.families)
        self.include_neg3 = include_neg3
        self.with_coverage = with_coverage
        self.addons = normalize_addons(addons)
        self.custom_vad_path = os.fspath(custom_vad_path) if custom_vad_path is not None else None
        custom_vad_tbl = (
            load_custom_vad(self.custom_vad_path, lemma_dict=self.lex.lemma_dict)
            if self.custom_vad_path is not None
            else None
        )
        self._addon_runner = (
            ModernAddonsRunner(
                addons=self.addons,
                custom_vad_table=custom_vad_tbl,
                ddr_model_id=ddr_model,
                zeroshot_model_id=zeroshot_model,
            )
            if (self.addons or custom_vad_tbl is not None)
            else None
        )
        self._all_families_default = (
            (self._family_set == frozenset(DEFAULT_FAMILIES))
            and include_neg3
            and not with_coverage
            and mode == "legacy"
            and self._addon_runner is None
        )
        self.header = build_header(self.families, include_neg3=include_neg3, with_coverage=with_coverage)
        if self._addon_runner is not None:
            self.header.extend(
                addon_headers(
                    self.addons,
                    has_custom_vad=(custom_vad_tbl is not None),
                    include_neg3=include_neg3,
                )
            )
        self._vader = (
            SentimentIntensityAnalyzer(self.lex.vader_lexicon_path, self.lex.vader_emoji_path)
            if "vader" in self._family_set
            else None
        )
        self._galc_word_cache: dict[str, tuple[tuple[int, int], ...]] = {}

    def _resolve_galc_word(self, tok: str) -> tuple[tuple[int, int], ...]:
        counts: dict[int, int] = {}
        exact = self.lex.galc_exact_map.get(tok)
        if exact is not None:
            for cat_idx, w in exact:
                counts[cat_idx] = counts.get(cat_idx, 0) + w
        node = self.lex.galc_prefix_trie
        for ch in tok:
            node = node.get(ch)
            if node is None:
                break
            hit = node.get(None)
            if hit is not None:
                for cat_idx, w in hit:
                    counts[cat_idx] = counts.get(cat_idx, 0) + w
        res = tuple(sorted(counts.items())) if counts else ()
        self._galc_word_cache[tok] = res
        return res

    def _galc_counts_all(self, text: str, nwords: int) -> list[float]:
        if nwords == 0:
            return [0] * len(GALC_KEYS)
        if not text.isascii() and any(ch in text for ch in _WEIRD_RE_CASE_CHARS):
            out: list[float] = []
            for pats in self.lex.galc_patterns:
                counter = 0
                for pat in pats:
                    counter += len(pat.findall(text))
                out.append(counter / nwords)
            return out

        text_lower = text.lower()
        counts = [0] * len(GALC_KEYS)
        cache = self._galc_word_cache
        resolve = self._resolve_galc_word
        for tok, freq in Counter(_WORD_RE.findall(text_lower)).items():
            hits = cache.get(tok)
            if hits is None:
                hits = resolve(tok)
            if hits:
                for cat_idx, w in hits:
                    counts[cat_idx] += freq * w
        for cat_idx, needle, pat in self.lex.galc_special_patterns:
            if needle in text_lower:
                counts[cat_idx] += len(pat.findall(text))
        return [c / nwords for c in counts]

    def _galc_counts_with_hits(self, text: str, nwords: int) -> tuple[list[float], int]:
        vals = self._galc_counts_all(text, nwords)
        return vals, int(round(sum(vals) * nwords)) if nwords > 0 else 0

    def _listdict_counts_all(self, in_text: list[str]) -> list[float]:
        nwords = len(in_text)
        n_cats = len(ALL_LISTDICT_KEYS)
        if nwords == 0:
            return [0] * n_cats
        counts = [0] * n_cats
        idx = self.lex.listdict_index
        for word, freq in Counter(in_text).items():
            cats = idx.get(word)
            if cats is not None:
                for k in cats:
                    counts[k] += freq
        return [c / nwords for c in counts]

    def _listdict_counts_with_hits(self, in_text: list[str]) -> tuple[list[float], int]:
        nwords = len(in_text)
        n_cats = len(ALL_LISTDICT_KEYS)
        if nwords == 0:
            return [0] * n_cats, 0
        counts = [0] * n_cats
        hits = 0
        idx = self.lex.listdict_index
        for word, freq in Counter(in_text).items():
            cats = idx.get(word)
            if cats is not None:
                hits += freq
                for k in cats:
                    counts[k] += freq
        return [c / nwords for c in counts], hits

    def _anew_single_pass_with_hits(self, in_text: list[str]) -> tuple[list[float], int]:
        nwords = len(in_text)
        if nwords == 0:
            return [0, 0, 0, 0, 0, 0], 0
        anew = self.lex.anew_effective
        hits = 0
        s0 = 0
        s1 = 0
        s2 = 0
        for word in in_text:
            vals = anew.get(word)
            if vals is not None:
                hits += 1
                s0 += vals[0]
                s1 += vals[1]
                s2 += vals[2]
        if hits == 0:
            return [0, 0.0, 0, 0.0, 0, 0.0], 0
        return [
            s0 / hits, s0 / nwords,
            s1 / hits, s1 / nwords,
            s2 / hits, s2 / nwords,
        ], hits

    def _anew_single_pass(self, in_text: list[str]) -> list[float]:
        return self._anew_single_pass_with_hits(in_text)[0]

    def _sentic_single_pass(self, in_text: list[str]) -> list[float]:
        """Reproduce Ngram_DataDict_counter across all 5 SenticNet dimensions in one pass."""
        n = len(in_text)
        if n == 0:
            return [0, 0, 0, 0, 0]
        sentic = self.lex.sentic_table
        multi_starts = self.lex.sentic_multi_starts
        lemma_dict = self.lex.lemma_dict

        c0 = 0
        c1 = 0
        c2 = 0
        c3 = 0
        c4 = 0
        position = 0
        denominator = 0

        while position < n:
            rem = n - position
            word = in_text[position]
            sv = sentic.get(word)
            if sv is None:
                lem = lemma_dict.get(word)
                if lem is not None:
                    sv = sentic.get(lem)

            if rem > 4:
                if word in multi_starts:
                    fivegram = " ".join(in_text[position:position + 4])
                    fv = sentic.get(fivegram)
                    if fv is not None:
                        c0 += fv[0]; c1 += fv[1]; c2 += fv[2]; c3 += fv[3]; c4 += fv[4]
                        denominator += 1
                        position += 4
                        continue
                    quadgram = " ".join(in_text[position:position + 3])
                    qv = sentic.get(quadgram)
                    if qv is not None:
                        c0 += qv[0]; c1 += qv[1]; c2 += qv[2]; c3 += qv[3]; c4 += qv[4]
                        denominator += 1
                        position += 4
                        continue
                    trigram = " ".join(in_text[position:position + 2])
                    tv = sentic.get(trigram)
                    if tv is not None:
                        c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                        denominator += 1
                        position += 3
                        continue
                bv = sentic.get(word)
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1
                    position += 2
                    continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
                continue

            if rem < 2:
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1

            bigram = " ".join(in_text[position:position + 1])
            bv = sentic.get(bigram)
            if n - position < 3:
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1
                    position += 2
                    continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1

            trigram = " ".join(in_text[position:position + 2])
            tv = sentic.get(trigram)
            if n - position < 4:
                if tv is not None:
                    c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                    denominator += 1
                    position += 3
                    continue
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1
                    position += 2
                    continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1

            quadgram = " ".join(in_text[position:position + 3])
            qv = sentic.get(quadgram)
            if n - position < 5:
                if qv is not None:
                    c0 += qv[0]; c1 += qv[1]; c2 += qv[2]; c3 += qv[3]; c4 += qv[4]
                    denominator += 1
                    position += 4
                    continue
                if tv is not None:
                    c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                    denominator += 1
                    position += 3
                    continue
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1
                    position += 2
                    continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1

            fivegram = " ".join(in_text[position:position + 4])
            if n - position > 4:
                fv = sentic.get(fivegram)
                if fv is not None:
                    c0 += fv[0]; c1 += fv[1]; c2 += fv[2]; c3 += fv[3]; c4 += fv[4]
                    denominator += 1
                    position += 4
                    continue
                if qv is not None:
                    c0 += qv[0]; c1 += qv[1]; c2 += qv[2]; c3 += qv[3]; c4 += qv[4]
                    denominator += 1
                    position += 4
                    continue
                if tv is not None:
                    c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                    denominator += 1
                    position += 3
                    continue
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1
                    position += 2
                    continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1

        if denominator == 0:
            return [0, 0, 0, 0, 0]
        return [
            c0 / denominator,
            c1 / denominator,
            c2 / denominator,
            c3 / denominator,
            c4 / denominator,
        ]

    def _sentic_legacy_with_hits(self, in_text: list[str]) -> tuple[list[float], int]:
        n = len(in_text)
        if n == 0:
            return [0, 0, 0, 0, 0], 0
        sentic = self.lex.sentic_table
        multi_starts = self.lex.sentic_multi_starts
        lemma_dict = self.lex.lemma_dict
        c0 = c1 = c2 = c3 = c4 = 0
        position = 0
        denominator = 0
        while position < n:
            rem = n - position
            word = in_text[position]
            sv = sentic.get(word)
            if sv is None:
                lem = lemma_dict.get(word)
                if lem is not None:
                    sv = sentic.get(lem)
            if rem > 4:
                if word in multi_starts:
                    fv = sentic.get(" ".join(in_text[position:position + 4]))
                    if fv is not None:
                        c0 += fv[0]; c1 += fv[1]; c2 += fv[2]; c3 += fv[3]; c4 += fv[4]
                        denominator += 1; position += 4; continue
                    qv = sentic.get(" ".join(in_text[position:position + 3]))
                    if qv is not None:
                        c0 += qv[0]; c1 += qv[1]; c2 += qv[2]; c3 += qv[3]; c4 += qv[4]
                        denominator += 1; position += 4; continue
                    tv = sentic.get(" ".join(in_text[position:position + 2]))
                    if tv is not None:
                        c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                        denominator += 1; position += 3; continue
                bv = sentic.get(word)
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1; position += 2; continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
                continue
            if rem < 2:
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
            bigram = " ".join(in_text[position:position + 1])
            bv = sentic.get(bigram)
            if n - position < 3:
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1; position += 2; continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
            trigram = " ".join(in_text[position:position + 2])
            tv = sentic.get(trigram)
            if n - position < 4:
                if tv is not None:
                    c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                    denominator += 1; position += 3; continue
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1; position += 2; continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
            quadgram = " ".join(in_text[position:position + 3])
            qv = sentic.get(quadgram)
            if n - position < 5:
                if qv is not None:
                    c0 += qv[0]; c1 += qv[1]; c2 += qv[2]; c3 += qv[3]; c4 += qv[4]
                    denominator += 1; position += 4; continue
                if tv is not None:
                    c0 += tv[0]; c1 += tv[1]; c2 += tv[2]; c3 += tv[3]; c4 += tv[4]
                    denominator += 1; position += 3; continue
                if bv is not None:
                    c0 += bv[0]; c1 += bv[1]; c2 += bv[2]; c3 += bv[3]; c4 += bv[4]
                    denominator += 1; position += 2; continue
                if sv is not None:
                    c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                    denominator += 1
                position += 1
        if denominator == 0:
            return [0, 0, 0, 0, 0], 0
        return [c0 / denominator, c1 / denominator, c2 / denominator, c3 / denominator, c4 / denominator], denominator

    def _sentic_corrected(self, in_text: list[str]) -> tuple[list[float], int]:
        """Corrected SenticNet matcher: exact 5/4/3/2/1-gram spans, no stale word, no cascade."""
        n = len(in_text)
        if n == 0:
            return [0, 0, 0, 0, 0], 0
        sentic = self.lex.sentic_table
        multi_starts = self.lex.sentic_multi_starts
        lemma_dict = self.lex.lemma_dict
        c0 = c1 = c2 = c3 = c4 = 0.0
        position = 0
        hits = 0
        while position < n:
            rem = n - position
            word = in_text[position]
            if word in multi_starts:
                matched = False
                for span in (5, 4, 3, 2):
                    if rem >= span:
                        gram = " ".join(in_text[position:position + span])
                        gv = sentic.get(gram)
                        if gv is not None:
                            c0 += gv[0]; c1 += gv[1]; c2 += gv[2]; c3 += gv[3]; c4 += gv[4]
                            hits += 1
                            position += span
                            matched = True
                            break
                if matched:
                    continue
            sv = sentic.get(word)
            if sv is None:
                lem = lemma_dict.get(word)
                if lem is not None:
                    sv = sentic.get(lem)
            if sv is not None:
                c0 += sv[0]; c1 += sv[1]; c2 += sv[2]; c3 += sv[3]; c4 += sv[4]
                hits += 1
            position += 1
        if hits == 0:
            return [0, 0, 0, 0, 0], 0
        return [c0 / hits, c1 / hits, c2 / hits, c3 / hits, c4 / hits], hits

    def _run_vader(self, raw_text: str) -> list[float | str]:
        try:
            vs = self._vader.polarity_scores(raw_text)
            return [vs["neg"], vs["neu"], vs["pos"], vs["compound"]]
        except UnicodeEncodeError:
            return ["Error", "Error", "Error", "Error"]

    def _run_lu_hui(self, in_text: list[str], nwords: int) -> list[float]:
        pos_count = 0
        neg_count = 0
        both_count = 0
        pos_words = self.lex.lu_hui_positive
        neg_words = self.lex.lu_hui_negative
        for word in in_text:
            if word in pos_words:
                pos_count += 1
                both_count += 1
            if word in neg_words:
                neg_count += 1
                both_count += 1
        return [
            safe_divide(pos_count, both_count),
            safe_divide(neg_count, both_count),
            safe_divide(pos_count, nwords),
            safe_divide(neg_count, nwords),
            proportion(pos_count, neg_count),
        ]

    def _run_lu_hui_with_hits(self, in_text: list[str], nwords: int) -> tuple[list[float], int]:
        pos_count = 0
        neg_count = 0
        both_count = 0
        pos_words = self.lex.lu_hui_positive
        neg_words = self.lex.lu_hui_negative
        for word in in_text:
            if word in pos_words:
                pos_count += 1
                both_count += 1
            if word in neg_words:
                neg_count += 1
                both_count += 1
        return [
            safe_divide(pos_count, both_count),
            safe_divide(neg_count, both_count),
            safe_divide(pos_count, nwords),
            safe_divide(neg_count, nwords),
            proportion(pos_count, neg_count),
        ], both_count

    def _run_lu_hui(self, in_text: list[str], nwords: int) -> list[float]:
        return self._run_lu_hui_with_hits(in_text, nwords)[0]

    def score_text(self, raw_text: str) -> tuple[int, list[float | str]]:
        if self.mode == "corrected":
            text, nwords, text_2, neg_3_text = _tokenize_corrected(raw_text)
        else:
            text, nwords, text_2, neg_3_text = _tokenize_legacy(raw_text)
        values: list[float | str] = []

        if self._all_families_default:
            # All Words
            ld_all = self._listdict_counts_all(text_2)
            values.extend(self._galc_counts_all(text, nwords))
            values.extend(ld_all[NRC_SLICE])
            values.extend(self._anew_single_pass(text_2))
            values.extend(self._sentic_single_pass(text_2))
            values.extend(self._run_vader(raw_text))
            values.extend(self._run_lu_hui(text_2, nwords))
            values.extend(ld_all[GI_SLICE])
            values.extend(ld_all[LASSWELL_SLICE])

            # Negation Controlled (neg_3)
            neg_3_joined = " ".join(neg_3_text)
            neg_3_galc_nwords = len(neg_3_joined.split())
            ld_neg = self._listdict_counts_all(neg_3_text)
            values.extend(self._galc_counts_all(neg_3_joined, neg_3_galc_nwords))
            values.extend(ld_neg[NRC_SLICE])
            values.extend(self._anew_single_pass(neg_3_text))
            values.extend(self._sentic_single_pass(neg_3_text))
            values.extend(self._run_lu_hui(neg_3_text, nwords))
            values.extend(ld_neg[GI_SLICE])
            values.extend(ld_neg[LASSWELL_SLICE])
            return nwords, values

        fams = self._family_set
        need_ld = bool(fams & {"emolex", "gi", "lasswell"})
        is_corr = self.mode == "corrected"

        def _append_variant(
            galc_text: str,
            galc_nwords: int,
            tokens: list[str],
            huliu_denom: int,
            include_vader: bool,
        ) -> None:
            ld_hits = 0
            galc_hits = 0
            anew_hits = 0
            sentic_hits = 0
            huliu_hits = 0

            if need_ld:
                ld_vals, ld_hits = self._listdict_counts_with_hits(tokens)
            else:
                ld_vals = []

            if "galc" in fams:
                g_vals, galc_hits = self._galc_counts_with_hits(galc_text, galc_nwords)
                values.extend(g_vals)
            if "emolex" in fams:
                values.extend(ld_vals[NRC_SLICE])
            if "anew" in fams:
                a_vals, anew_hits = self._anew_single_pass_with_hits(tokens)
                values.extend(a_vals)
            if "sentic" in fams:
                if is_corr:
                    s_vals, sentic_hits = self._sentic_corrected(tokens)
                else:
                    s_vals, sentic_hits = self._sentic_legacy_with_hits(tokens)
                values.extend(s_vals)
            if include_vader and "vader" in fams:
                values.extend(self._run_vader(raw_text))
            if "huliu" in fams:
                h_vals, huliu_hits = self._run_lu_hui_with_hits(tokens, huliu_denom)
                values.extend(h_vals)
            if "gi" in fams:
                values.extend(ld_vals[GI_SLICE])
            if "lasswell" in fams:
                values.extend(ld_vals[LASSWELL_SLICE])

            if self.with_coverage:
                if "galc" in fams:
                    values.append(galc_hits)
                if need_ld:
                    values.append(ld_hits)
                if "anew" in fams:
                    values.append(anew_hits)
                if "sentic" in fams:
                    values.append(sentic_hits)
                if "huliu" in fams:
                    values.append(huliu_hits)

        _append_variant(text, nwords, text_2, len(text_2) if is_corr else nwords, include_vader=True)
        if self.include_neg3:
            neg_3_joined = " ".join(neg_3_text)
            neg_3_galc_nwords = len(neg_3_joined.split())
            _append_variant(
                neg_3_joined,
                neg_3_galc_nwords,
                neg_3_text,
                len(neg_3_text) if is_corr else nwords,
                include_vader=False,
            )

        if self._addon_runner is not None:
            runner = self._addon_runner
            if "afinn" in self.addons:
                values.extend(runner.score_afinn_text(text))
                if self.include_neg3:
                    values.extend(runner.score_afinn_text(" ".join(neg_3_text)))
            if runner.custom_vad_table is not None:
                values.extend(runner.score_custom_vad_tokens(text_2))
                if self.include_neg3:
                    values.extend(runner.score_custom_vad_tokens(neg_3_text))
            if "ddr" in self.addons:
                values.extend(runner.score_ddr_batch([text])[0])
            if "zeroshot" in self.addons:
                values.extend(runner.score_zeroshot_batch([raw_text])[0])

        return nwords, values


_WORKER_ENGINE: SeanceEngine | None = None


def _worker_init(
    data_dir: str | None,
    mode: str,
    families: tuple[str, ...] | None,
    include_neg3: bool,
    with_coverage: bool,
    addons: tuple[str, ...],
    custom_vad_path: str | None,
) -> None:
    global _WORKER_ENGINE
    lex = load_lexicons(data_dir)
    _WORKER_ENGINE = SeanceEngine(
        lex,
        mode=mode,
        families=families,
        include_neg3=include_neg3,
        with_coverage=with_coverage,
        addons=addons,
        custom_vad_path=custom_vad_path,
    )


def _worker_score_file_batch(paths: list[str]) -> list[tuple[str, int, list[float | str]]]:
    assert _WORKER_ENGINE is not None
    eng = _WORKER_ENGINE
    out: list[tuple[str, int, list[float | str]]] = []
    for p in paths:
        fname = os.path.basename(p)
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
        nwords, vals = eng.score_text(raw_text)
        out.append((fname, nwords, vals))
    return out


def _worker_score_doc_batch(docs: list[tuple[str, str]]) -> list[tuple[str, int, list[float | str]]]:
    assert _WORKER_ENGINE is not None
    eng = _WORKER_ENGINE
    out: list[tuple[str, int, list[float | str]]] = []
    for fname, raw_text in docs:
        nwords, vals = eng.score_text(raw_text)
        out.append((fname, nwords, vals))
    return out


def _chunked(seq: list, size: int) -> list[list]:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def process_corpus(
    input_path: str | os.PathLike[str],
    outfile: str | os.PathLike[str],
    data_dir: str | os.PathLike[str] | None = None,
    mode: str = "legacy",
    *,
    workers: int = 1,
    fmt: str = "auto",
    use_float32: bool = False,
    round_digits: int | None = None,
    families: Sequence[str] | str | None = None,
    include_neg3: bool = True,
    with_coverage: bool = False,
    addons: Sequence[str] | str | None = None,
    custom_vad_path: str | os.PathLike[str] | None = None,
    ddr_model: str = DEFAULT_DDR_MODEL,
    zeroshot_model: str = DEFAULT_ZEROSHOT_MODEL,
    text_col: str | None = None,
    id_col: str | None = None,
    diff_report: str | os.PathLike[str] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[int, float]:
    if mode == "revised":
        mode = "corrected"
    n_workers = min(max(1, workers), MAX_WORKERS)
    out_fmt = infer_output_format(outfile, fmt)
    norm_fams = normalize_families(families)
    norm_addons = normalize_addons(addons)
    neural_addons = tuple(a for a in norm_addons if a in ("ddr", "zeroshot"))
    fast_addons = tuple(a for a in norm_addons if a not in ("ddr", "zeroshot"))
    cvad_str = os.fspath(custom_vad_path) if custom_vad_path is not None else None
    in_p = Path(input_path)
    is_dir = in_p.is_dir()

    lex = load_lexicons(data_dir)
    engine = SeanceEngine(
        lex,
        mode=mode,
        families=norm_fams,
        include_neg3=include_neg3,
        with_coverage=with_coverage,
        addons=fast_addons,
        custom_vad_path=cvad_str,
    )
    full_header = list(engine.header)
    if neural_addons:
        full_header.extend(addon_headers(neural_addons, has_custom_vad=False, include_neg3=include_neg3))

    if is_dir:
        file_paths = iter_input_paths(in_p)
        n_docs = len(file_paths)
        table_docs: list[tuple[str, str]] | None = None
    else:
        table_docs = load_table_docs(in_p, text_col=text_col, id_col=id_col)
        file_paths = []
        n_docs = len(table_docs)

    t0 = time.perf_counter()

    def _iter_base_rows():
        processed = 0
        if progress_cb is not None:
            progress_cb(0, n_docs)
        if n_workers <= 1:
            if is_dir:
                for p in file_paths:
                    fname = os.path.basename(p)
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        raw_text = f.read()
                    nwords, vals = engine.score_text(raw_text)
                    processed += 1
                    if progress_cb is not None and (processed % 16 == 0 or processed == n_docs):
                        progress_cb(processed, n_docs)
                    yield fname, nwords, vals
            else:
                assert table_docs is not None
                for fname, raw_text in table_docs:
                    nwords, vals = engine.score_text(raw_text)
                    processed += 1
                    if progress_cb is not None and (processed % 16 == 0 or processed == n_docs):
                        progress_cb(processed, n_docs)
                    yield fname, nwords, vals
        else:
            chunk_size = max(16, min(128, (n_docs + n_workers * 4 - 1) // (n_workers * 4)))
            d_arg = os.fspath(data_dir) if data_dir is not None else None
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_worker_init,
                initargs=(d_arg, mode, norm_fams, include_neg3, with_coverage, fast_addons, cvad_str),
            ) as pool:
                if is_dir:
                    batches = _chunked(file_paths, chunk_size)
                    for res_batch in pool.map(_worker_score_file_batch, batches):
                        processed += len(res_batch)
                        if progress_cb is not None:
                            progress_cb(processed, n_docs)
                        for row in res_batch:
                            yield row
                else:
                    assert table_docs is not None
                    batches = _chunked(table_docs, chunk_size)
                    for res_batch in pool.map(_worker_score_doc_batch, batches):
                        processed += len(res_batch)
                        if progress_cb is not None:
                            progress_cb(processed, n_docs)
                        for row in res_batch:
                            yield row

    if neural_addons:
        base_rows = list(_iter_base_rows())
        if is_dir:
            raw_texts = [open(p, "r", encoding="utf-8", errors="ignore").read() for p in file_paths]
        else:
            assert table_docs is not None
            raw_texts = [t for _, t in table_docs]
        neural_runner = ModernAddonsRunner(
            addons=neural_addons,
            ddr_model_id=ddr_model,
            zeroshot_model_id=zeroshot_model,
        )
        ddr_rows = (
            neural_runner.score_ddr_batch([t.replace("‘", "'").replace("’", "'") for t in raw_texts])
            if "ddr" in neural_addons
            else None
        )
        zs_rows = neural_runner.score_zeroshot_batch(raw_texts) if "zeroshot" in neural_addons else None
        merged_rows = []
        for idx, (fname, nwords, vals) in enumerate(base_rows):
            ext = list(vals)
            if ddr_rows is not None:
                ext.extend(ddr_rows[idx])
            if zs_rows is not None:
                ext.extend(zs_rows[idx])
            merged_rows.append((fname, nwords, ext))
        row_iter = iter(merged_rows)
    else:
        row_iter = _iter_base_rows()

    rfc_csv = mode == "corrected"
    if out_fmt == "parquet":
        write_parquet_rows(outfile, full_header, row_iter, use_float32=use_float32)
    elif out_fmt == "csv.gz":
        write_csv_rows(
            outfile, full_header, row_iter, gzip_out=True, rfc_csv=rfc_csv, round_digits=round_digits
        )
    else:
        write_csv_rows(
            outfile, full_header, row_iter, gzip_out=False, rfc_csv=rfc_csv, round_digits=round_digits
        )

    dt = time.perf_counter() - t0

    if diff_report is not None:
        generate_diff_report(
            input_path,
            diff_report,
            lexicons=lex,
            families=norm_fams,
            include_neg3=include_neg3,
            text_col=text_col,
            id_col=id_col,
        )

    if manifest_path is not None:
        out_p = Path(outfile)
        manifest = {
            "tool": "seance_fast",
            "version": __version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "mode": mode,
            "families": list(norm_fams),
            "include_neg3": bool(include_neg3),
            "with_coverage": bool(with_coverage),
            "addons": list(norm_addons),
            "custom_vad": str(custom_vad_path) if custom_vad_path is not None else None,
            "workers": n_workers,
            "output_format": out_fmt,
            "float32": bool(use_float32),
            "input_path": str(in_p),
            "input_kind": "dir" if is_dir else "table",
            "input_sha256": None if is_dir else sha256_file(in_p),
            "output_path": str(out_p),
            "output_sha256": sha256_file(out_p),
            "output_bytes": out_p.stat().st_size,
            "n_docs": n_docs,
            "n_columns": len(full_header),
            "elapsed_seconds": round(dt, 6),
        }
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return n_docs, dt


def generate_diff_report(
    input_path: str | os.PathLike[str],
    report_path: str | os.PathLike[str],
    *,
    lexicons: LexiconBundle | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    families: Sequence[str] | str | None = None,
    include_neg3: bool = True,
    text_col: str | None = None,
    id_col: str | None = None,
) -> str:
    """Compare legacy vs corrected scoring across a corpus and write a summary report."""
    lex = lexicons if lexicons is not None else load_lexicons(data_dir)
    norm_fams = normalize_families(families)
    eng_leg = SeanceEngine(lex, mode="legacy", families=norm_fams, include_neg3=include_neg3)
    eng_cor = SeanceEngine(lex, mode="corrected", families=norm_fams, include_neg3=include_neg3)

    in_p = Path(input_path)
    if in_p.is_dir():
        docs_iter = (
            (os.path.basename(p), open(p, "r", encoding="utf-8", errors="ignore").read())
            for p in iter_input_paths(in_p)
        )
    else:
        docs_iter = iter(load_table_docs(in_p, text_col=text_col, id_col=id_col))

    feature_names = eng_leg.header[2:]
    n_feat = len(feature_names)
    changed = [0] * n_feat
    sum_abs = [0.0] * n_feat
    max_abs = [0.0] * n_feat
    sum_leg = [0.0] * n_feat
    sum_cor = [0.0] * n_feat
    n_docs = 0

    for _, raw_text in docs_iter:
        n_docs += 1
        _, v_leg = eng_leg.score_text(raw_text)
        _, v_cor = eng_cor.score_text(raw_text)
        for j in range(n_feat):
            a = v_leg[j]
            b = v_cor[j]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff = abs(float(b) - float(a))
                sum_leg[j] += float(a)
                sum_cor[j] += float(b)
                if diff > 0.0:
                    changed[j] += 1
                    sum_abs[j] += diff
                    if diff > max_abs[j]:
                        max_abs[j] = diff

    cols_with_diff = sum(1 for c in changed if c > 0)
    overall_mean = (sum(sum_abs) / (n_docs * n_feat)) if (n_docs > 0 and n_feat > 0) else 0.0
    overall_max = max(max_abs) if max_abs else 0.0

    rows = []
    for j, name in enumerate(feature_names):
        if n_docs > 0 and changed[j] > 0:
            rows.append((
                sum_abs[j] / n_docs,
                max_abs[j],
                100.0 * changed[j] / n_docs,
                sum_leg[j] / n_docs,
                sum_cor[j] / n_docs,
                name,
            ))
    rows.sort(reverse=True)

    lines = [
        "SEANCE Legacy vs Corrected Diff Report",
        f"input={os.fspath(input_path)}",
        f"docs={n_docs}",
        f"shared_numeric_columns={n_feat}",
        f"columns_with_any_diff={cols_with_diff}",
        f"overall_mean_abs_diff={overall_mean:.6f}",
        f"overall_max_abs_diff={overall_max:.6f}",
        "",
        "Top 20 Most Affected Columns (sorted by mean_abs_diff):",
        "column | pct_docs_changed | mean_abs_diff | max_abs_diff | mean_legacy | mean_corrected",
    ]
    for mad, mxd, pct, ml, mc, name in rows[:20]:
        lines.append(f"{name} | {pct:.1f}% | {mad:.6f} | {mxd:.6f} | {ml:.6f} | {mc:.6f}")

    report_text = "\n".join(lines) + "\n"
    Path(report_path).write_text(report_text, encoding="utf-8")
    return report_text


def process_directory(
    indir: str | os.PathLike[str],
    outfile: str | os.PathLike[str],
    data_dir: str | os.PathLike[str] | None = None,
    mode: str = "legacy",
) -> tuple[int, float]:
    return process_corpus(indir, outfile, data_dir=data_dir, mode=mode)
