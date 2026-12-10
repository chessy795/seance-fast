"""Opt-in modern sentiment & NLP addons for seance_fast (zero network downloads).

All heavy dependencies (afinn, sentence_transformers, transformers, torch) are
imported lazily only when explicitly requested by the user. HuggingFace models
are always loaded with ``local_files_only=True``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

VALID_ADDONS = ("afinn", "ddr", "zeroshot")
DEFAULT_DDR_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ZEROSHOT_MODEL = "MoritzLaurer/ModernBERT-base-zeroshot-v2.0"

# Seed prototypes for Distributed Dictionary Representations (Garten et al., 2018)
DDR_PROTOTYPES: dict[str, str] = {
    "ddr_positive": "happy joyful wonderful love excellent pleasant good gratitude",
    "ddr_negative": "sad angry terrible hate awful unpleasant bad grief",
    "ddr_social_order": "authority duty law order justice respect ethics community",
    "ddr_cognition": "think know reason understand analyze explain cause solve",
    "ddr_joy": "joy delight happiness cheerful bliss gladness rejoice",
    "ddr_anger": "anger rage furious outrage resentment hostility irritate",
    "ddr_fear": "fear afraid terror panic dread anxiety horror alarm",
    "ddr_sadness": "sadness sorrow grief despair mournful lonely gloom",
}

ZEROSHOT_LABELS: list[str] = [
    "positive sentiment",
    "negative sentiment",
    "joy",
    "anger",
    "fear",
    "sadness",
]
ZEROSHOT_COLS: list[str] = [
    "zs_positive",
    "zs_negative",
    "zs_joy",
    "zs_anger",
    "zs_fear",
    "zs_sadness",
]


def normalize_addons(addons: Sequence[str] | str | None) -> tuple[str, ...]:
    if addons is None:
        return ()
    if isinstance(addons, str):
        raw = [x.strip().lower() for x in addons.split(",") if x.strip()]
    else:
        raw = [str(x).strip().lower() for x in addons if str(x).strip()]
    chosen: set[str] = set()
    for item in raw:
        if item not in VALID_ADDONS:
            raise ValueError(f"Unknown addon '{item}'. Valid: {VALID_ADDONS}")
        chosen.add(item)
    return tuple(a for a in VALID_ADDONS if a in chosen)


def load_custom_vad(
    tsv_path: str | os.PathLike[str],
    lemma_dict: dict[str, str] | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Load tab-separated VAD norms (word, valence, arousal, dominance) with optional lemma fallback."""
    p = Path(tsv_path)
    if not p.is_file():
        raise FileNotFoundError(f"Custom VAD lexicon file not found: {p}")

    base: dict[str, tuple[float, float, float]] = {}
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            try:
                v, a, d = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError:
                continue  # header row
            base[parts[0].strip().lower()] = (v, a, d)

    if not lemma_dict:
        return base
    effective = dict(base)
    for w, lem in lemma_dict.items():
        if w not in effective and lem in base:
            effective[w] = base[lem]
    return effective


def addon_headers(
    addons: tuple[str, ...],
    has_custom_vad: bool = False,
    include_neg3: bool = False,
) -> list[str]:
    cols: list[str] = []
    variants = ("", "_neg_3") if include_neg3 else ("",)
    if "afinn" in addons:
        for pos in variants:
            cols.extend(["afinn_sum" + pos, "afinn_mean" + pos, "afinn_hits" + pos])
    if has_custom_vad:
        for pos in variants:
            cols.extend([
                "custom_vad_valence" + pos,
                "custom_vad_arousal" + pos,
                "custom_vad_dominance" + pos,
                "custom_vad_hits" + pos,
            ])
    if "ddr" in addons:
        cols.extend(DDR_PROTOTYPES.keys())
    if "zeroshot" in addons:
        cols.extend(ZEROSHOT_COLS)
    return cols


@dataclass
class ModernAddonsRunner:
    addons: tuple[str, ...] = ()
    custom_vad_table: dict[str, tuple[float, float, float]] | None = None
    ddr_model_id: str = DEFAULT_DDR_MODEL
    zeroshot_model_id: str = DEFAULT_ZEROSHOT_MODEL
    _afinn: object | None = field(default=None, init=False, repr=False)
    _ddr_model: object | None = field(default=None, init=False, repr=False)
    _ddr_proto_vecs: object | None = field(default=None, init=False, repr=False)
    _zs_pipe: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "afinn" in self.addons:
            from afinn import Afinn
            self._afinn = Afinn()

    def _ensure_ddr(self) -> None:
        if self._ddr_model is not None:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.ddr_model_id, local_files_only=True)
            proto_texts = list(DDR_PROTOTYPES.values())
            proto_vecs = model.encode(proto_texts, normalize_embeddings=True, show_progress_bar=False)
        except Exception as exc:
            raise FileNotFoundError(
                f"Local cached DDR model '{self.ddr_model_id}' not available "
                f"(local_files_only=True; no downloads performed): {exc}"
            ) from exc
        self._ddr_model = model
        self._ddr_proto_vecs = proto_vecs

    def _ensure_zeroshot(self) -> None:
        if self._zs_pipe is not None:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            tok = AutoTokenizer.from_pretrained(self.zeroshot_model_id, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                self.zeroshot_model_id, local_files_only=True
            )
            self._zs_pipe = pipeline("zero-shot-classification", model=mdl, tokenizer=tok, device=-1)
        except Exception as exc:
            raise FileNotFoundError(
                f"Local cached zero-shot model '{self.zeroshot_model_id}' not available "
                f"(local_files_only=True; no downloads performed): {exc}"
            ) from exc

    def score_afinn_text(self, text: str) -> list[float | int]:
        assert self._afinn is not None
        scores = self._afinn.scores(text)
        hits = len(scores)
        if hits == 0:
            return [0.0, 0.0, 0]
        total = float(sum(scores))
        return [total, total / hits, hits]

    def score_custom_vad_tokens(self, tokens: Sequence[str]) -> list[float | int]:
        assert self.custom_vad_table is not None
        tbl = self.custom_vad_table
        hits = 0
        sv = sa = sd = 0.0
        for tok in tokens:
            entry = tbl.get(tok)
            if entry is not None:
                hits += 1
                sv += entry[0]
                sa += entry[1]
                sd += entry[2]
        if hits == 0:
            return [0.0, 0.0, 0.0, 0]
        return [sv / hits, sa / hits, sd / hits, hits]

    def score_ddr_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_ddr()
        import numpy as np

        doc_vecs = self._ddr_model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        sims = np.asarray(doc_vecs) @ np.asarray(self._ddr_proto_vecs).T
        return [[float(x) for x in row] for row in sims]

    def score_zeroshot_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_zeroshot()
        out_rows: list[list[float]] = []
        results = self._zs_pipe(texts, ZEROSHOT_LABELS, multi_label=True, batch_size=16)
        if isinstance(results, dict):
            results = [results]
        for res in results:
            label_scores = dict(zip(res["labels"], res["scores"]))
            out_rows.append([float(label_scores.get(lbl, 0.0)) for lbl in ZEROSHOT_LABELS])
        return out_rows
