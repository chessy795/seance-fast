"""Table input loading and compact output writers (CSV, csv.gz, Parquet) for seance_fast."""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

TEXT_CANDIDATES = ("text", "clean_text", "usertext", "content", "body", "postings", "comment", "review")
ID_CANDIDATES = ("doc_id", "id", "ID", "document_id", "filename")


def infer_output_format(outfile: str | os.PathLike[str], fmt: str = "auto") -> str:
    if fmt != "auto":
        return fmt
    name = os.fspath(outfile).lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith(".csv.gz") or name.endswith(".gz"):
        return "csv.gz"
    return "csv"


def iter_input_paths(indir: str | os.PathLike[str]) -> list[str]:
    return glob.glob(os.path.join(os.fspath(indir), "*.txt"))


def load_table_docs(
    table_path: str | os.PathLike[str],
    text_col: str | None = None,
    id_col: str | None = None,
) -> list[tuple[str, str]]:
    """Load (doc_id, text) pairs from .csv, .tsv, .parquet, or .jsonl."""
    p = Path(table_path)
    suf = p.suffix.lower()
    if suf == ".jsonl" or p.name.lower().endswith(".jsonl"):
        rows: list[dict] = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            return []
        cols = list(rows[0].keys())
        tcol = text_col or next((c for c in TEXT_CANDIDATES if c in cols), cols[0])
        icol = id_col or next((c for c in ID_CANDIDATES if c in cols), None)
        return [
            (str(r[icol]) if icol and r.get(icol) is not None else f"doc_{i:05d}.txt", str(r.get(tcol) or ""))
            for i, r in enumerate(rows)
        ]

    import pandas as pd

    if suf == ".csv":
        df = pd.read_csv(p, encoding="utf-8")
    elif suf == ".tsv":
        df = pd.read_csv(p, sep="\t", encoding="utf-8")
    elif suf == ".parquet":
        df = pd.read_parquet(p)
    else:
        raise ValueError(f"Unsupported input file format: {p}")

    cols = list(df.columns)
    tcol = text_col or next((c for c in TEXT_CANDIDATES if c in cols), cols[0])
    if tcol not in df.columns:
        raise ValueError(f"Text column '{tcol}' not found in {cols}")
    icol = id_col or next((c for c in ID_CANDIDATES if c in cols), None)
    if icol and icol not in df.columns:
        raise ValueError(f"ID column '{icol}' not found in {cols}")

    texts = df[tcol].fillna("").astype(str).tolist()
    if icol:
        ids = df[icol].astype(str).tolist()
    else:
        ids = [f"doc_{i:05d}.txt" for i in range(len(texts))]
    return list(zip(ids, texts))


def _format_val(v: float | str, round_digits: int | None) -> str:
    if round_digits is not None and isinstance(v, float):
        return str(round(v, round_digits))
    return str(v)


def format_legacy_csv_line(fname: str, nwords: int, values: Sequence[float | str], round_digits: int | None = None) -> str:
    if round_digits is None:
        vals_str = ",".join(map(str, values))
    else:
        vals_str = ",".join(_format_val(v, round_digits) for v in values)
    return "{0}, {1}, {2}\n".format(fname, nwords, vals_str)


def write_parquet_rows(
    outfile: str | os.PathLike[str],
    header: Sequence[str],
    rows: Iterable[tuple[str, int, Sequence[float | str]]],
    use_float32: bool = False,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    row_list = list(rows)
    n_cols = len(header)
    col_data: list[list] = [[] for _ in range(n_cols)]
    for fname, nwords, vals in row_list:
        col_data[0].append(fname)
        col_data[1].append(int(nwords))
        for j, v in enumerate(vals, start=2):
            col_data[j].append(v)

    arrays = [
        pa.array(col_data[0], type=pa.string()),
        pa.array(col_data[1], type=pa.int64()),
    ]
    ftype = pa.float32() if use_float32 else pa.float64()
    for j in range(2, n_cols):
        col = col_data[j]
        if any(isinstance(x, str) for x in col):
            arrays.append(pa.array([str(x) for x in col], type=pa.string()))
        else:
            arrays.append(pa.array(col, type=ftype))

    table = pa.Table.from_arrays(arrays, names=list(header))
    pq.write_table(table, os.fspath(outfile), compression="zstd")


def write_csv_rows(
    outfile: str | os.PathLike[str],
    header: Sequence[str],
    rows: Iterable[tuple[str, int, Sequence[float | str]]],
    *,
    gzip_out: bool = False,
    rfc_csv: bool = False,
    round_digits: int | None = None,
) -> None:
    opener = (
        (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="" if rfc_csv else None))
        if gzip_out
        else (lambda p: open(p, "w", encoding="utf-8", newline="" if rfc_csv else None))
    )
    with opener(outfile) as outf:
        if rfc_csv:
            writer = csv.writer(outf)
            writer.writerow(header)
            for fname, nwords, vals in rows:
                if round_digits is not None:
                    formatted = [round(v, round_digits) if isinstance(v, float) else v for v in vals]
                else:
                    formatted = vals
                writer.writerow([fname, nwords, *formatted])
        else:
            outf.write(",".join(header) + "\n")
            for fname, nwords, vals in rows:
                outf.write(format_legacy_csv_line(fname, nwords, vals, round_digits=round_digits))
