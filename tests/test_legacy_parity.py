"""Legacy byte-for-byte parity tests against original SEANCE 1.2.0 outputs."""
from pathlib import Path

from seance_fast.engine import process_directory

WORK_DIR = Path(__file__).resolve().parent.parent.parent
ORIG_N200 = WORK_DIR / "out_orig_n200.csv"
CORPUS_N200 = WORK_DIR / "corpus_pydoc" / "n200"


def test_legacy_matches_original_n200_bytes(tmp_path: Path) -> None:
    out_csv = tmp_path / "fast_n200.csv"
    n, _ = process_directory(CORPUS_N200, out_csv, mode="legacy")
    assert n == 200
    assert out_csv.read_bytes() == ORIG_N200.read_bytes()
