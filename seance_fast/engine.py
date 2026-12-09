"""Core SEANCE 1.2.0 lexicon scoring engine (legacy baseline, step 0)."""
from __future__ import annotations

import glob
import os
import re
from collections import Counter
from pathlib import Path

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
from .vader_legacy import SentimentIntensityAnalyzer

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


def build_legacy_header() -> list[str]:
    header = ["filename", "nwords"]
    for pos in ("", "_neg_3"):
        header.extend(k + pos for k in GALC_KEYS)
        header.extend(k.replace("NRC", "EmoLex") + pos for k in NRC_KEYS)
        header.extend([
            "Valence" + pos, "Valence_nwords" + pos,
            "Arousal" + pos, "Arousal_nwords" + pos,
            "Dominance" + pos, "Dominance_nwords" + pos,
        ])
        header.extend([
            "pleasantness" + pos, "attention" + pos, "sensitivity" + pos,
            "aptitude" + pos, "polarity" + pos,
        ])
        if pos == "":
            header.extend(["vader_negative", "vader_neutral", "vader_positive", "vader_compound"])
        header.extend([
            "hu_liu_pos_perc" + pos, "hu_liu_neg_perc" + pos,
            "hu_liu_pos_nwords" + pos, "hu_liu_neg_nwords" + pos,
            "hu_liu_prop" + pos,
        ])
        header.extend(k + pos for k in GI_KEYS)
        header.extend(k + pos for k in LASSWELL_KEYS)
    return header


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


class SeanceEngine:
    def __init__(self, lexicons: LexiconBundle, mode: str = "legacy") -> None:
        if mode != "legacy":
            raise ValueError(f"Unsupported mode: {mode}")
        self.lex = lexicons
        self.mode = mode
        self.header = build_legacy_header()
        self._vader = SentimentIntensityAnalyzer(
            self.lex.vader_lexicon_path, self.lex.vader_emoji_path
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

    def _anew_single_pass(self, in_text: list[str]) -> list[float]:
        nwords = len(in_text)
        if nwords == 0:
            return [0, 0, 0, 0, 0, 0]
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
            return [0, 0.0, 0, 0.0, 0, 0.0]
        return [
            s0 / hits, s0 / nwords,
            s1 / hits, s1 / nwords,
            s2 / hits, s2 / nwords,
        ]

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

    def score_text(self, raw_text: str) -> tuple[int, list[float | str]]:
        text, nwords, text_2, neg_3_text = _tokenize_legacy(raw_text)
        values: list[float | str] = []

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


def process_directory(
    indir: str | os.PathLike[str],
    outfile: str | os.PathLike[str],
    data_dir: str | os.PathLike[str] | None = None,
    mode: str = "legacy",
) -> tuple[int, float]:
    import time

    lex = load_lexicons(data_dir)
    engine = SeanceEngine(lex, mode=mode)
    filenames = glob.glob(os.path.join(os.fspath(indir), "*.txt"))

    t0 = time.perf_counter()
    with open(outfile, "w", encoding="utf-8") as outf:
        outf.write(",".join(engine.header) + "\n")
        for filename in filenames:
            fname = os.path.basename(filename)
            with open(filename, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            nwords, values = engine.score_text(raw_text)
            vals_str = ",".join(str(v) for v in values)
            outf.write("{0}, {1}, {2}\n".format(fname, nwords, vals_str))
    dt = time.perf_counter() - t0
    return len(filenames), dt
