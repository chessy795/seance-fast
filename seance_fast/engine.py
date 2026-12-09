"""Core SEANCE 1.2.0 lexicon scoring engine (legacy baseline, step 0)."""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

from .lexicons import GALC_KEYS, GI_KEYS, LASSWELL_KEYS, NRC_KEYS, LexiconBundle, load_lexicons
from .vader_legacy import SentimentIntensityAnalyzer

PUNCTUATION = (".", "!", "?", ",", ":", ";", "'", '"')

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
    text = re.sub("‘", "'", raw_text)
    text = re.sub("’", "'", text)
    nwords = len(text.split())

    pre_text = raw_text.lower().split()
    text_2: list[str] = []
    for word in pre_text:
        if len(word) < 1:
            continue
        if len(word) == 1 and word in PUNCTUATION:
            continue
        if word[-1] in PUNCTUATION:
            word = word[:-1]
        if word[0] in PUNCTUATION:
            word = word[1:]
        text_2.append(word)

    neg_3_text: list[str] = []
    neg_check: list[str] = []
    for item in text_2:
        neg_check.append(item)
        if len(neg_check) > 4:
            neg_check = neg_check[1:]
        checker = 0
        for w in neg_check:
            if w in NEG_LIST:
                checker += 1
        if checker > 0:
            continue
        neg_3_text.append(item)

    return text, nwords, text_2, neg_3_text


class SeanceEngine:
    def __init__(self, lexicons: LexiconBundle, mode: str = "legacy") -> None:
        if mode != "legacy":
            raise ValueError(f"Unsupported mode in step 0: {mode}")
        self.lex = lexicons
        self.mode = mode
        self.header = build_legacy_header()

    def _regex_count(self, key: str, text: str) -> float:
        counter = 0
        nwords = len(text.split())
        for item in self.lex.affect_dict[key]:
            if item == "":
                continue
            if item[-1] == "*":
                my_regex = r"\b" + item[0:-1] + r".*?\b"
            else:
                my_regex = r"\b" + item + r"\b"
            counter += len(re.findall(my_regex, text, re.IGNORECASE))
        return safe_divide(counter, nwords)

    def _listdict_count(self, key: str, in_text: list[str]) -> float:
        counter = 0
        nwords = len(in_text)
        target = self.lex.gi_dict[key]
        lemma_dict = self.lex.lemma_dict
        for word in in_text:
            if word in target:
                counter += 1
            elif word in lemma_dict and lemma_dict[word] in target:
                counter += 1
        return safe_divide(counter, nwords)

    def _datadict_count(self, in_text: list[str], data_dict: dict[str, str], number: int) -> float:
        counter = 0
        sum_counter = 0
        nwords = len(in_text)
        lemma_dict = self.lex.lemma_dict
        for word in in_text:
            if word in data_dict:
                counter += 1
                sum_counter += float(data_dict[word])
            elif word in lemma_dict and lemma_dict[word] in data_dict:
                counter += 1
                sum_counter += float(data_dict[lemma_dict[word]])
        if number == 0:
            return safe_divide(sum_counter, counter)
        return safe_divide(sum_counter, nwords)

    def _ngram_datadict_count(self, in_text: list[str], data_dict: dict[str, str]) -> float:
        counter = 0
        position = 0
        denominator = 0
        lemma_dict = self.lex.lemma_dict

        def single_count(word: str) -> int:
            if word in data_dict:
                return 1
            if word in lemma_dict and lemma_dict[word] in data_dict:
                return 2
            return 0

        def ngram_count(gram: str, n: int) -> int:
            return n if gram in data_dict else 0

        for _ in in_text:
            if position > len(in_text) - 1:
                continue
            word = in_text[position]
            if len(in_text[position:]) < 2:
                sc = single_count(word)
                if sc == 1:
                    counter += float(data_dict[word])
                    denominator += 1
                    position += 1
                elif sc == 2:
                    counter += float(data_dict[lemma_dict[word]])
                    denominator += 1
                    position += 1
                else:
                    position += 1

            bigram = " ".join(in_text[position:position + 1])
            if len(in_text[position:]) < 3:
                yes = ngram_count(bigram, 2)
                if yes > 0:
                    counter += float(data_dict[bigram])
                    denominator += 1
                    position += yes
                    continue
                sc = single_count(word)
                if sc == 1:
                    counter += float(data_dict[word])
                    denominator += 1
                    position += 1
                elif sc == 2:
                    counter += float(data_dict[lemma_dict[word]])
                    denominator += 1
                    position += 1
                else:
                    position += 1

            trigram = " ".join(in_text[position:position + 2])
            if len(in_text[position:]) < 4:
                yes = ngram_count(trigram, 3)
                if yes > 0:
                    counter += float(data_dict[trigram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(bigram, 2)
                if yes > 0:
                    counter += float(data_dict[bigram])
                    denominator += 1
                    position += yes
                    continue
                sc = single_count(word)
                if sc == 1:
                    counter += float(data_dict[word])
                    denominator += 1
                    position += 1
                elif sc == 2:
                    counter += float(data_dict[lemma_dict[word]])
                    denominator += 1
                    position += 1
                else:
                    position += 1

            quadgram = " ".join(in_text[position:position + 3])
            if len(in_text[position:]) < 5:
                yes = ngram_count(quadgram, 4)
                if yes > 0:
                    counter += float(data_dict[quadgram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(trigram, 3)
                if yes > 0:
                    counter += float(data_dict[trigram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(bigram, 2)
                if yes > 0:
                    counter += float(data_dict[bigram])
                    denominator += 1
                    position += yes
                    continue
                sc = single_count(word)
                if sc == 1:
                    counter += float(data_dict[word])
                    denominator += 1
                    position += 1
                elif sc == 2:
                    counter += float(data_dict[lemma_dict[word]])
                    denominator += 1
                    position += 1
                else:
                    position += 1

            fivegram = " ".join(in_text[position:position + 4])
            if len(in_text[position:]) > 4:
                yes = ngram_count(fivegram, 4)
                if yes > 0:
                    counter += float(data_dict[fivegram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(quadgram, 4)
                if yes > 0:
                    counter += float(data_dict[quadgram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(trigram, 3)
                if yes > 0:
                    counter += float(data_dict[trigram])
                    denominator += 1
                    position += yes
                    continue
                yes = ngram_count(bigram, 2)
                if yes > 0:
                    counter += float(data_dict[bigram])
                    denominator += 1
                    position += yes
                    continue
                sc = single_count(word)
                if sc == 1:
                    counter += float(data_dict[word])
                    denominator += 1
                    position += 1
                elif sc == 2:
                    counter += float(data_dict[lemma_dict[word]])
                    denominator += 1
                    position += 1
                else:
                    position += 1

        return safe_divide(counter, denominator)

    def _run_vader(self, raw_text: str) -> list[float | str]:
        try:
            analyzer = SentimentIntensityAnalyzer(
                self.lex.vader_lexicon_path, self.lex.vader_emoji_path
            )
            vs = analyzer.polarity_scores(raw_text)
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
        for key in GALC_KEYS:
            values.append(self._regex_count(key, text))
        for key in NRC_KEYS:
            values.append(self._listdict_count(key, text_2))
        for dd in (self.lex.valence, self.lex.arousal, self.lex.dominance):
            values.append(self._datadict_count(text_2, dd, 0))
            values.append(self._datadict_count(text_2, dd, 1))
        for dd in (
            self.lex.pleasantness, self.lex.attention, self.lex.sensitivity,
            self.lex.aptitude, self.lex.polarity,
        ):
            values.append(self._ngram_datadict_count(text_2, dd))
        values.extend(self._run_vader(raw_text))
        values.extend(self._run_lu_hui(text_2, nwords))
        for key in GI_KEYS:
            values.append(self._listdict_count(key, text_2))
        for key in LASSWELL_KEYS:
            values.append(self._listdict_count(key, text_2))

        # Negation Controlled (neg_3)
        neg_3_joined = " ".join(neg_3_text)
        for key in GALC_KEYS:
            values.append(self._regex_count(key, neg_3_joined))
        for key in NRC_KEYS:
            values.append(self._listdict_count(key, neg_3_text))
        for dd in (self.lex.valence, self.lex.arousal, self.lex.dominance):
            values.append(self._datadict_count(neg_3_text, dd, 0))
            values.append(self._datadict_count(neg_3_text, dd, 1))
        for dd in (
            self.lex.pleasantness, self.lex.attention, self.lex.sensitivity,
            self.lex.aptitude, self.lex.polarity,
        ):
            values.append(self._ngram_datadict_count(neg_3_text, dd))
        values.extend(self._run_lu_hui(neg_3_text, nwords))
        for key in GI_KEYS:
            values.append(self._listdict_count(key, neg_3_text))
        for key in LASSWELL_KEYS:
            values.append(self._listdict_count(key, neg_3_text))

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
