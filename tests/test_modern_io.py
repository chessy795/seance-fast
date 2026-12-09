"""Tests for multi-core workers, table inputs, Parquet/csv.gz outputs, and column subsetting."""
import gzip
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from seance_fast.engine import process_corpus

WORK_DIR = Path(__file__).resolve().parent.parent.parent
ORIG_N200 = WORK_DIR / "out_orig_n200.csv"
CORPUS_N200 = WORK_DIR / "corpus_pydoc" / "n200"


def test_multicore_workers_matches_original_n200_bytes(tmp_path: Path) -> None:
    out_csv = tmp_path / "fast_w4_n200.csv"
    n, _ = process_corpus(CORPUS_N200, out_csv, mode="legacy", workers=4)
    assert n == 200
    assert out_csv.read_bytes() == ORIG_N200.read_bytes()


def test_parquet_float32_and_csv_gz_roundtrip(tmp_path: Path) -> None:
    out_pq = tmp_path / "n200.parquet"
    out_gz = tmp_path / "n200.csv.gz"

    n1, _ = process_corpus(CORPUS_N200, out_pq, mode="legacy", fmt="parquet", use_float32=True)
    n2, _ = process_corpus(CORPUS_N200, out_gz, mode="legacy", fmt="csv.gz")
    assert n1 == 200 and n2 == 200

    table = pq.read_table(out_pq)
    assert table.num_rows == 200
    assert table.num_columns == 498
    df_pq = table.to_pandas()
    df_orig = pd.read_csv(ORIG_N200, skipinitialspace=True)
    assert list(df_pq["filename"]) == list(df_orig["filename"])
    assert (df_pq["vader_compound"] - df_orig["vader_compound"]).abs().max() < 1e-5

    with gzip.open(out_gz, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) == 201


def test_csv_table_input_matches_directory_scoring(tmp_path: Path) -> None:
    docs = sorted(CORPUS_N200.glob("*.txt"))[:10]
    in_csv = tmp_path / "sample.csv"
    pd.DataFrame({
        "doc_id": [p.name for p in docs],
        "text": [p.read_text(encoding="utf-8") for p in docs],
    }).to_csv(in_csv, index=False)

    out_table = tmp_path / "from_table.csv"
    n, _ = process_corpus(in_csv, out_table, mode="legacy")
    assert n == 10
    orig_lines = ORIG_N200.read_text(encoding="utf-8").splitlines()[:11]
    got_lines = out_table.read_text(encoding="utf-8").splitlines()
    assert got_lines == orig_lines


def test_families_subset_and_no_neg3(tmp_path: Path) -> None:
    out_pq = tmp_path / "subset.parquet"
    n, _ = process_corpus(
        CORPUS_N200,
        out_pq,
        mode="legacy",
        families="vader,huliu",
        include_neg3=False,
    )
    assert n == 200
    table = pq.read_table(out_pq)
    # filename + nwords + 4 vader + 5 hu_liu = 11 columns
    assert table.column_names == [
        "filename",
        "nwords",
        "vader_negative",
        "vader_neutral",
        "vader_positive",
        "vader_compound",
        "hu_liu_pos_perc",
        "hu_liu_neg_perc",
        "hu_liu_pos_nwords",
        "hu_liu_neg_nwords",
        "hu_liu_prop",
    ]
