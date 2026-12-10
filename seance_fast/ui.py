"""Offline local editorial Web UI for seance_fast (stdlib ThreadingHTTPServer)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .engine import (
    DEFAULT_FAMILIES,
    MAX_WORKERS,
    NEG_SET,
    NEG_SET_CORRECTED,
    PUNCTUATION,
    _SENTENCE_END_CHARS,
    _SENTENCE_END_STRIP,
    SeanceEngine,
    normalize_families,
    process_corpus,
)
from .lexicons import LexiconBundle, default_data_dir, load_lexicons
from .modern_addons import VALID_ADDONS, normalize_addons


def _find_index_html() -> Path:
    candidates = [
        Path(__file__).resolve().parent / "static" / "index.html",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "seance_fast" / "static" / "index.html")
        candidates.insert(1, Path(meipass) / "static" / "index.html")
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


INDEX_HTML_PATH = _find_index_html()

_ACTIVE_WEBVIEW_WINDOW: Any = None
_BROWSE_LOCK = threading.Lock()


def set_webview_window(window: Any) -> None:
    global _ACTIVE_WEBVIEW_WINDOW
    _ACTIVE_WEBVIEW_WINDOW = window

_LEXICON_CACHE_LOCK = threading.Lock()
_LEXICON_CACHE: dict[str, LexiconBundle] = {}

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _get_lexicons(data_dir: str | None = None) -> LexiconBundle:
    key = str(Path(data_dir).resolve()) if data_dir else "__default__"
    with _LEXICON_CACHE_LOCK:
        cached = _LEXICON_CACHE.get(key)
        if cached is None:
            cached = load_lexicons(data_dir)
            _LEXICON_CACHE[key] = cached
        return cached


def _classify_feature_family(col: str) -> tuple[str, str]:
    variant = "_neg_3" if col.endswith("_neg_3") else "all_words"
    base = col[:-6] if col.endswith("_neg_3") else col
    if base.startswith("afinn_"):
        return "afinn", variant
    if base.endswith("_GALC") or base in ("Positive_GALC", "Negative_GALC", "galc_hits"):
        return "galc", variant
    if base.endswith("_NRC") or base == "nrc_hits":
        return "emolex", variant
    if base.endswith("_GI") or base == "gi_hits":
        return "gi", variant
    if base.endswith("_Lasswell") or base == "lasswell_hits":
        return "lasswell", variant
    if base.startswith("vader_"):
        return "vader", variant
    if base.startswith("hu_liu_"):
        return "huliu", variant
    if base in (
        "Valence",
        "Valence_nwords",
        "Arousal",
        "Arousal_nwords",
        "Dominance",
        "Dominance_nwords",
        "anew_hits",
    ):
        return "anew", variant
    if base in ("pleasantness", "attention", "sensitivity", "aptitude", "polarity", "sentic_hits"):
        return "sentic", variant
    return "other", variant


def _attribute_defect(col: str) -> str:
    fam, variant = _classify_feature_family(col)
    if fam == "sentic":
        return "SenticNet 2–5-gram span & tail-token handling"
    if fam == "huliu" and variant == "_neg_3":
        return "Hu-Liu _neg_3 slice-length normalization & negation scope"
    if variant == "_neg_3":
        return "Sentence-bounded _neg_3 scope & unified n't"
    return "Tokenization / normalization difference"


def trace_negation_tokens(raw_text: str, limit: int = 160) -> list[dict[str, Any]]:
    """Trace token-level legacy vs corrected 3-left negation masking for UI display."""
    annotations: list[dict[str, Any]] = []
    cooldown_leg = 0
    for para_idx, para in enumerate(raw_text.lower().split("\n\n")):
        cooldown_cor = 0
        for raw_tok in para.split():
            if not raw_tok:
                continue
            ends_sent = raw_tok.rstrip(_SENTENCE_END_STRIP).endswith(_SENTENCE_END_CHARS)
            if len(raw_tok) == 1 and raw_tok in PUNCTUATION:
                if ends_sent:
                    cooldown_cor = 0
                continue
            word = raw_tok
            if word[-1] in PUNCTUATION:
                word = word[:-1]
            if word and word[0] in PUNCTUATION:
                word = word[1:]

            if word in NEG_SET:
                cooldown_leg = 4
            neg_leg = cooldown_leg > 0
            if cooldown_leg > 0:
                cooldown_leg -= 1

            is_neg_cor = (word in NEG_SET_CORRECTED) or word.endswith("n't")
            if is_neg_cor:
                cooldown_cor = 4
            neg_cor = cooldown_cor > 0
            if cooldown_cor > 0:
                cooldown_cor -= 1
            if ends_sent:
                cooldown_cor = 0

            if len(annotations) < limit:
                annotations.append({
                    "token": word or raw_tok,
                    "is_negator": (word in NEG_SET) or is_neg_cor,
                    "negated_legacy": neg_leg,
                    "negated_corrected": neg_cor,
                    "sentence_end": ends_sent,
                    "para_break": False,
                })
        if para_idx == 0 and annotations and len(annotations) < limit:
            annotations[-1]["para_break"] = True
    return annotations


def inspect_text_payload(payload: dict[str, Any]) -> dict[str, Any]:
    text = str(payload.get("text") or "")
    data_dir = payload.get("data_dir") or None
    families = normalize_families(payload.get("families"))
    include_neg3 = bool(payload.get("include_neg3", True))
    with_coverage = bool(payload.get("with_coverage", True))
    raw_addons = payload.get("addons")
    norm_addons = tuple(a for a in normalize_addons(raw_addons) if a == "afinn")

    lex = _get_lexicons(data_dir)
    eng_leg = SeanceEngine(
        lex,
        mode="legacy",
        families=families,
        include_neg3=include_neg3,
        with_coverage=with_coverage,
        addons=norm_addons,
    )
    eng_cor = SeanceEngine(
        lex,
        mode="corrected",
        families=families,
        include_neg3=include_neg3,
        with_coverage=with_coverage,
        addons=norm_addons,
    )
    nwords_leg, vals_leg = eng_leg.score_text(text)
    nwords_cor, vals_cor = eng_cor.score_text(text)

    names = eng_leg.header[2:]
    rows: list[dict[str, Any]] = []
    diffs: list[dict[str, Any]] = []
    coverage_diffs: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}

    for col, a, b in zip(names, vals_leg, vals_cor):
        fam, variant = _classify_feature_family(col)
        fa = float(a) if isinstance(a, (int, float)) else 0.0
        fb = float(b) if isinstance(b, (int, float)) else 0.0
        delta = fb - fa
        is_hit = col.endswith("_hits") or "_hits_" in col
        entry = {
            "feature": col,
            "family": fam,
            "variant": variant,
            "legacy": fa,
            "corrected": fb,
            "delta": delta,
            "is_coverage": is_hit,
        }
        rows.append(entry)
        by_name[col] = entry
        if abs(delta) > 1e-12:
            diff_item = {**entry, "abs_delta": abs(delta), "cause": _attribute_defect(col)}
            if is_hit:
                coverage_diffs.append(diff_item)
            else:
                diffs.append(diff_item)

    diffs.sort(key=lambda r: r["abs_delta"], reverse=True)
    coverage_diffs.sort(key=lambda r: r["abs_delta"], reverse=True)

    summary_keys = [
        ("vader_compound", "VADER Compound"),
        ("polarity", "SenticNet Polarity"),
        ("pleasantness", "SenticNet Pleasantness"),
        ("hu_liu_pos_nwords", "Hu-Liu Pos / Words"),
        ("Valence", "ANEW Valence"),
    ]
    summary_cards: list[dict[str, Any]] = [
        {"key": "nwords", "label": "Word Count", "legacy": nwords_leg, "corrected": nwords_cor, "delta": nwords_cor - nwords_leg}
    ]
    for k, label in summary_keys:
        if k in by_name:
            item = by_name[k]
            summary_cards.append({
                "key": k,
                "label": label,
                "legacy": item["legacy"],
                "corrected": item["corrected"],
                "delta": item["delta"],
            })

    token_annotations = trace_negation_tokens(text) if (text.strip() and include_neg3) else []
    top_diff = diffs[0] if diffs else (coverage_diffs[0] if coverage_diffs else None)

    return {
        "empty_input": nwords_cor == 0,
        "nwords": nwords_cor,
        "n_features": len(rows),
        "n_changed": len(diffs),
        "n_coverage_changed": len(coverage_diffs),
        "top_diff": top_diff,
        "summary_cards": summary_cards[:6],
        "token_annotations": token_annotations,
        "diffs": diffs,
        "coverage_diffs": coverage_diffs,
        "rows": rows,
    }


def _browse_os_dialog(kind: str, default_ext: str = ".parquet") -> str:
    with _BROWSE_LOCK:
        win = _ACTIVE_WEBVIEW_WINDOW
        if win is not None:
            import webview

            if kind == "dir":
                res = win.create_file_dialog(webview.FOLDER_DIALOG)
                return res[0] if res else ""
            if kind == "save":
                ftypes = ("Parquet (*.parquet)", "Gzipped CSV (*.csv.gz)", "CSV (*.csv)")
                res = win.create_file_dialog(
                    webview.SAVE_DIALOG,
                    save_filename=f"seance_results{default_ext}",
                    file_types=ftypes,
                )
                return res if isinstance(res, str) else (res[0] if res else "")
            if kind == "results":
                res = win.create_file_dialog(
                    webview.OPEN_DIALOG,
                    allow_multiple=False,
                    file_types=("Scored SEANCE outputs (*.parquet;*.csv;*.csv.gz)", "All files (*.*)"),
                )
                return res[0] if res else ""
            ftypes = (
                ("VAD TSV (*.tsv;*.txt;*.csv)",)
                if kind == "vad"
                else ("Corpus tables (*.parquet;*.csv;*.tsv;*.jsonl)", "All files (*.*)")
            )
            res = win.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=ftypes)
            return res[0] if res else ""

        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        try:
            if kind == "dir":
                return filedialog.askdirectory(parent=root, title="Select Input Corpus Folder") or ""
            if kind == "save":
                return (
                    filedialog.asksaveasfilename(
                        parent=root,
                        title="Choose Output Results File",
                        defaultextension=default_ext,
                        initialfile=f"seance_results{default_ext}",
                        filetypes=[
                            ("ZSTD Parquet", "*.parquet"),
                            ("Gzipped CSV", "*.csv.gz"),
                            ("CSV", "*.csv"),
                            ("All files", "*.*"),
                        ],
                    )
                    or ""
                )
            if kind == "vad":
                return (
                    filedialog.askopenfilename(
                        parent=root,
                        title="Select Custom VAD Lexicon (.tsv)",
                        filetypes=[("TSV files", "*.tsv *.txt *.csv"), ("All files", "*.*")],
                    )
                    or ""
                )
            if kind == "results":
                return (
                    filedialog.askopenfilename(
                        parent=root,
                        title="Select Scored SEANCE Results (.parquet / .csv)",
                        filetypes=[
                            ("Scored outputs", "*.parquet *.csv *.csv.gz"),
                            ("All files", "*.*"),
                        ],
                    )
                    or ""
                )
            return (
                filedialog.askopenfilename(
                    parent=root,
                    title="Select Corpus Table",
                    filetypes=[
                        ("Supported tables", "*.parquet *.csv *.tsv *.jsonl"),
                        ("All files", "*.*"),
                    ],
                )
                or ""
            )
        finally:
            root.destroy()


def _read_table_any(path: Path):
    import pandas as pd

    name = path.name.lower()
    if name.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif name.endswith(".tsv"):
        df = pd.read_csv(path, sep="\t", encoding="utf-8")
    elif name.endswith(".csv") or name.endswith(".csv.gz"):
        df = pd.read_csv(path, encoding="utf-8", skipinitialspace=True)
    elif name.endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported results/table file: {path}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _two_sided_t_p(t_val: float, df_dof: float) -> float:
    if not math.isfinite(t_val):
        return 1.0
    try:
        from scipy.stats import t as student_t  # optional in slim frozen exe

        return float(2.0 * student_t.sf(abs(t_val), max(df_dof, 1.0)))
    except Exception:
        return float(math.erfc(abs(t_val) / math.sqrt(2.0)))


def analyze_corpus_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute APA descriptives, histogram, coverage audit, and optional 2-group comparison."""
    import numpy as np
    import pandas as pd

    raw_res = str(payload.get("results_path") or "").strip()
    if not raw_res:
        raise ValueError("results_path is required.")
    res_p = Path(raw_res)
    if not res_p.is_file():
        raise FileNotFoundError(f"Results file not found: {res_p}")

    df = _read_table_any(res_p)
    n_docs = len(df)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        raise ValueError("No numeric feature columns found in results file.")

    # Optional source table for grouping columns (label, domain, condition)
    group_df = df
    raw_src = str(payload.get("source_path") or "").strip()
    if raw_src:
        src_p = Path(raw_src)
        if src_p.is_file():
            src_tbl = _read_table_any(src_p)
            if len(src_tbl) == n_docs:
                group_df = src_tbl

    ignored_meta = {"filename", "doc_id", "id", "ID", "text", "clean_text", "body", "content", "review"}
    available_group_cols: list[str] = []
    for col in group_df.columns:
        if col in ignored_meta or col.endswith("_hits") or col.endswith("_hits_neg_3"):
            continue
        if col in numeric_cols and group_df is df:
            # Allow integer binary indicators like 0/1 label only if <= 5 distinct values
            uniq = group_df[col].dropna().nunique()
            if not (2 <= uniq <= 5 and pd.api.types.is_integer_dtype(group_df[col])):
                continue
        else:
            uniq = group_df[col].dropna().nunique()
            if not (2 <= uniq <= 8):
                continue
        available_group_cols.append(col)

    core_order = [
        "nwords",
        "vader_compound",
        "vader_positive",
        "vader_negative",
        "polarity",
        "pleasantness",
        "aptitude",
        "hu_liu_pos_nwords",
        "hu_liu_neg_nwords",
        "Valence",
        "Arousal",
        "Dominance",
        "afinn_mean",
        "custom_vad_valence",
    ]
    desc_cols = [c for c in core_order if c in numeric_cols]
    if not desc_cols:
        desc_cols = numeric_cols[:10]

    descriptives: list[dict[str, Any]] = []
    for col in desc_cols:
        arr = df[col].dropna().to_numpy(dtype=np.float64)
        if arr.size == 0:
            continue
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        q25, mdn, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        skew = float(np.mean(((arr - mean) / sd) ** 3)) if sd > 1e-12 else 0.0
        descriptives.append({
            "feature": col,
            "n": int(arr.size),
            "mean": mean,
            "sd": sd,
            "median": float(mdn),
            "iqr": float(q75 - q25),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "skew": skew,
            "zero_pct": float(100.0 * np.mean(arr == 0.0)),
        })

    # Histogram for requested index
    hist_col = str(payload.get("hist_col") or "").strip()
    if hist_col not in numeric_cols:
        hist_col = next((c for c in ("vader_compound", "polarity", "Valence", "nwords") if c in numeric_cols), numeric_cols[0])
    h_arr = df[hist_col].dropna().to_numpy(dtype=np.float64)
    if h_arr.size > 0:
        counts, edges = np.histogram(h_arr, bins=20)
        h_mean = float(np.mean(h_arr))
        h_sd = float(np.std(h_arr, ddof=1)) if h_arr.size > 1 else 0.0
        h_mdn = float(np.median(h_arr))
        h_skew = float(np.mean(((h_arr - h_mean) / h_sd) ** 3)) if h_sd > 1e-12 else 0.0
        h_zero = float(100.0 * np.mean(h_arr == 0.0))
    else:
        counts, edges = np.zeros(1, dtype=int), np.array([0.0, 1.0])
        h_mean = h_sd = h_mdn = h_skew = h_zero = 0.0

    histogram = {
        "feature": hist_col,
        "n": int(h_arr.size),
        "counts": [int(x) for x in counts],
        "edges": [float(x) for x in edges],
        "mean": h_mean,
        "sd": h_sd,
        "median": h_mdn,
        "skew": h_skew,
        "zero_pct": h_zero,
    }

    # Lexicon Coverage Audit
    cov_specs = [
        ("ANEW", "anew_hits", ("Valence", "Arousal", "Dominance")),
        ("SenticNet", "sentic_hits", ("polarity", "pleasantness")),
        ("Hu-Liu", "hu_liu_hits", ("hu_liu_pos_nwords", "hu_liu_neg_nwords")),
        ("VADER", None, ("vader_positive", "vader_negative")),
        ("GALC", "galc_hits", ("Positive_GALC", "Negative_GALC")),
        ("GI/NRC/Lasswell", "listdict_hits", ("Positiv_GI", "Positive_NRC")),
        ("AFINN-165", "afinn_hits", ("afinn_sum",)),
        ("Custom VAD", "custom_vad_hits", ("custom_vad_valence",)),
    ]
    coverage: list[dict[str, Any]] = []
    for label, hit_col, fallback_cols in cov_specs:
        if hit_col and hit_col in df.columns:
            vals = df[hit_col].fillna(0.0).to_numpy(dtype=np.float64)
            coverage.append({
                "family": label,
                "pct_nonzero": float(100.0 * np.mean(vals > 0.0)),
                "mean_hits": float(np.mean(vals)),
                "has_exact_hits": True,
            })
        else:
            present = [c for c in fallback_cols if c in df.columns]
            if present:
                sub = df[present].fillna(0.0).abs().to_numpy(dtype=np.float64)
                nz = np.any(sub > 0.0, axis=1)
                coverage.append({
                    "family": label,
                    "pct_nonzero": float(100.0 * np.mean(nz)),
                    "mean_hits": None,
                    "has_exact_hits": False,
                })

    # Optional 2-group Welch t + Cohen's d + BH-FDR comparison
    req_gcol = str(payload.get("group_col") or "").strip()
    if req_gcol not in available_group_cols:
        req_gcol = next((c for c in ("label", "sentiment", "domain", "condition") if c in available_group_cols), "")
        if not req_gcol and available_group_cols:
            req_gcol = available_group_cols[0]

    group_comparison = None
    if req_gcol:
        s_grp = group_df[req_gcol]
        vc = s_grp.dropna().value_counts()
        if len(vc) >= 2:
            g_a, g_b = vc.index[0], vc.index[1]
            m_a = (s_grp == g_a).to_numpy()
            m_b = (s_grp == g_b).to_numpy()
            n_a, n_b = int(m_a.sum()), int(m_b.sum())
            if n_a >= 2 and n_b >= 2:
                raw_tests: list[dict[str, Any]] = []
                skip = {"filename", "nwords", req_gcol}
                for col in numeric_cols:
                    if col in skip or col.endswith("_hits") or "_hits_" in col:
                        continue
                    arr_all = df[col].to_numpy(dtype=np.float64)
                    xa = arr_all[m_a]
                    xb = arr_all[m_b]
                    xa = xa[np.isfinite(xa)]
                    xb = xb[np.isfinite(xb)]
                    if xa.size < 2 or xb.size < 2:
                        continue
                    ma, mb = float(np.mean(xa)), float(np.mean(xb))
                    va, vb = float(np.var(xa, ddof=1)), float(np.var(xb, ddof=1))
                    denom_se = math.sqrt(va / xa.size + vb / xb.size)
                    sp = math.sqrt(((xa.size - 1) * va + (xb.size - 1) * vb) / max(xa.size + xb.size - 2, 1))
                    if denom_se <= 1e-12 or sp <= 1e-12:
                        continue
                    t_val = (mb - ma) / denom_se
                    # Welch-Satterthwaite degrees of freedom
                    num_df = (va / xa.size + vb / xb.size) ** 2
                    den_df = ((va / xa.size) ** 2) / (xa.size - 1) + ((vb / xb.size) ** 2) / (xb.size - 1)
                    dof = num_df / max(den_df, 1e-12)
                    p_val = _two_sided_t_p(t_val, dof)
                    d_val = (mb - ma) / sp
                    raw_tests.append({
                        "feature": col,
                        "mean_a": ma,
                        "sd_a": math.sqrt(va),
                        "mean_b": mb,
                        "sd_b": math.sqrt(vb),
                        "t_stat": float(t_val),
                        "p_value": float(p_val),
                        "cohen_d": float(d_val),
                        "abs_d": abs(float(d_val)),
                    })
                # Benjamini-Hochberg FDR across tested indices
                m_tests = len(raw_tests)
                if m_tests > 0:
                    order = sorted(range(m_tests), key=lambda idx: raw_tests[idx]["p_value"])
                    q_prev = 1.0
                    for rank_rev in range(m_tests - 1, -1, -1):
                        idx = order[rank_rev]
                        rank = rank_rev + 1
                        q = min(q_prev, raw_tests[idx]["p_value"] * m_tests / rank)
                        raw_tests[idx]["q_fdr"] = float(min(1.0, q))
                        q_prev = q
                raw_tests.sort(key=lambda r: r["abs_d"], reverse=True)
                group_comparison = {
                    "group_col": req_gcol,
                    "group_a": str(g_a),
                    "group_b": str(g_b),
                    "n_a": n_a,
                    "n_b": n_b,
                    "n_tested": m_tests,
                    "rows": raw_tests[:14],
                }

    return {
        "results_path": str(res_p),
        "n_docs": n_docs,
        "n_columns": len(df.columns),
        "numeric_cols": numeric_cols,
        "descriptives": descriptives,
        "histogram": histogram,
        "coverage": coverage,
        "available_group_cols": available_group_cols,
        "group_comparison": group_comparison,
    }


def _is_inside_original(path: Path) -> bool:
    parts = [p.lower() for p in path.resolve().parts]
    return "original" in parts


def _run_batch_job(job_id: str, params: dict[str, Any]) -> None:
    t_start = time.perf_counter()

    def _on_progress(done: int, total: int) -> None:
        dt_now = max(time.perf_counter() - t_start, 1e-6)
        pct = round(100.0 * done / total, 1) if total > 0 else 100.0
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].update({
                    "processed_docs": done,
                    "total_docs": total,
                    "pct": pct,
                    "live_docs_per_sec": round(done / dt_now, 1),
                })

    try:
        n_docs, dt = process_corpus(
            params["input_path"],
            params["outfile"],
            data_dir=params["data_dir"],
            mode=params["mode"],
            workers=params["workers"],
            fmt=params["fmt"],
            use_float32=params["use_float32"],
            families=params["families"],
            include_neg3=params["include_neg3"],
            with_coverage=params["with_coverage"],
            addons=params["addons"],
            custom_vad_path=params["custom_vad_path"],
            text_col=params["text_col"],
            id_col=params["id_col"],
            diff_report=params["diff_report"],
            manifest_path=params["manifest_path"],
            progress_cb=_on_progress,
        )
        out_p = Path(params["outfile"])
        out_bytes = out_p.stat().st_size if out_p.is_file() else 0
        diff_preview = ""
        if params["diff_report"] and Path(params["diff_report"]).is_file():
            diff_preview = Path(params["diff_report"]).read_text(encoding="utf-8", errors="replace")

        with _JOBS_LOCK:
            _JOBS[job_id].update({
                "status": "done",
                "processed_docs": n_docs,
                "total_docs": n_docs,
                "pct": 100.0,
                "n_docs": n_docs,
                "elapsed_seconds": round(dt, 4),
                "docs_per_sec": round((n_docs / dt) if dt > 0 else 0.0, 2),
                "output_bytes": out_bytes,
                "input_path": str(params["input_path"]),
                "outfile": str(out_p),
                "manifest_path": str(params["manifest_path"]) if params["manifest_path"] else None,
                "diff_report_path": str(params["diff_report"]) if params["diff_report"] else None,
                "diff_report_preview": diff_preview,
            })
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id].update({"status": "error", "error": str(exc)})


def start_batch_job(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    input_raw = str(payload.get("input_path") or "").strip()
    outfile_raw = str(payload.get("outfile") or "").strip()
    if not input_raw or not outfile_raw:
        return HTTPStatus.BAD_REQUEST, {"error": "Both input_path and outfile are required."}

    in_p = Path(input_raw)
    out_p = Path(outfile_raw)
    if not in_p.exists():
        return HTTPStatus.BAD_REQUEST, {"error": f"Input path not found: {in_p}"}
    if _is_inside_original(out_p):
        return HTTPStatus.BAD_REQUEST, {"error": "Refusing to write inside original/ reference directory."}

    mode = str(payload.get("mode") or "corrected")
    if mode == "revised":
        mode = "corrected"
    if mode not in ("legacy", "corrected"):
        return HTTPStatus.BAD_REQUEST, {"error": f"Invalid mode: {mode}"}

    workers = min(max(1, int(payload.get("workers") or 1)), MAX_WORKERS)
    fmt = str(payload.get("fmt") or "auto")
    use_float32 = bool(payload.get("use_float32", True))
    families = normalize_families(payload.get("families"))
    include_neg3 = bool(payload.get("include_neg3", True))
    with_coverage = bool(payload.get("with_coverage", False))
    norm_addons = tuple(a for a in normalize_addons(payload.get("addons")) if a == "afinn")

    write_manifest = bool(payload.get("write_manifest", True))
    write_diff = bool(payload.get("write_diff_report", False))
    manifest_path = out_p.with_suffix(out_p.suffix + ".manifest.json") if write_manifest else None
    diff_report = out_p.with_suffix(out_p.suffix + ".diff.txt") if write_diff else None

    with _JOBS_LOCK:
        active = next((jid for jid, j in _JOBS.items() if j["status"] == "running"), None)
        if active is not None:
            return HTTPStatus.CONFLICT, {"error": f"A batch job ({active}) is already running."}
        job_id = uuid.uuid4().hex[:10]
        _JOBS[job_id] = {"job_id": job_id, "status": "running", "outfile": str(out_p)}

    out_p.parent.mkdir(parents=True, exist_ok=True)
    custom_vad_raw = str(payload.get("custom_vad_path") or "").strip() or None
    params = {
        "input_path": in_p,
        "outfile": out_p,
        "data_dir": payload.get("data_dir") or None,
        "mode": mode,
        "workers": workers,
        "fmt": fmt,
        "use_float32": use_float32,
        "families": families,
        "include_neg3": include_neg3,
        "with_coverage": with_coverage,
        "addons": norm_addons or None,
        "custom_vad_path": custom_vad_raw,
        "text_col": payload.get("text_col") or None,
        "id_col": payload.get("id_col") or None,
        "diff_report": diff_report,
        "manifest_path": manifest_path,
    }
    t = threading.Thread(target=_run_batch_job, args=(job_id, params), daemon=True)
    t.start()
    return HTTPStatus.ACCEPTED, {"job_id": job_id, "status": "running"}


class SeanceRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return  # keep terminal output quiet unless debugging

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            if not INDEX_HTML_PATH.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static UI asset missing."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                INDEX_HTML_PATH.read_bytes(),
            )
            return

        if route == "/api/health":
            dd_str = ""
            lex_ready = False
            try:
                dd = default_data_dir()
                dd_str = str(dd)
                lex_ready = (dd / "inquirerbasic.txt").is_file()
            except Exception:
                lex_ready = False
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "version": __version__,
                    "default_data_dir": dd_str,
                    "lexicons_ready": lex_ready,
                    "max_workers": MAX_WORKERS,
                    "families": list(DEFAULT_FAMILIES),
                    "addons": list(VALID_ADDONS),
                    "desktop_mode": _ACTIVE_WEBVIEW_WINDOW is not None,
                },
            )
            return

        m = re.fullmatch(r"/api/jobs/([A-Za-z0-9_-]+)", route)
        if m:
            job_id = m.group(1)
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                snapshot = dict(job) if job is not None else None
            if snapshot is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown job_id: {job_id}"})
                return
            self._send_json(HTTPStatus.OK, snapshot)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
            return

        if route == "/api/inspect":
            try:
                result = inspect_text_payload(payload)
                self._send_json(HTTPStatus.OK, result)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/api/browse":
            try:
                kind = str(payload.get("kind") or "dir")
                default_ext = str(payload.get("default_ext") or ".parquet")
                chosen = _browse_os_dialog(kind, default_ext=default_ext)
                self._send_json(HTTPStatus.OK, {"path": chosen})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/api/open-folder":
            try:
                raw_path = str(payload.get("path") or "").strip()
                p = Path(raw_path)
                target = p if p.is_dir() else p.parent
                if not target.is_dir():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Folder not found: {target}"})
                    return
                if hasattr(os, "startfile"):
                    os.startfile(str(target))
                self._send_json(HTTPStatus.OK, {"opened": str(target)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/api/analyze-corpus":
            try:
                body = analyze_corpus_payload(payload)
                self._send_json(HTTPStatus.OK, body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if route == "/api/jobs":
            try:
                status, body = start_batch_job(payload)
                self._send_json(status, body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), SeanceRequestHandler)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="seance_fast.ui",
        description="Launch offline editorial Web UI for seance_fast.",
    )
    p.add_argument("--port", type=int, default=8765, help="Local TCP port on 127.0.0.1 (default: 8765)")
    p.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = create_server(host="127.0.0.1", port=args.port)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"SEANCE-Fast offline UI listening at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
