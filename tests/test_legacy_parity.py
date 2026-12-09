"""Legacy byte-for-byte parity tests against original SEANCE 1.2.0 outputs."""
from pathlib import Path

from seance_fast.engine import SeanceEngine, process_directory
from seance_fast.lexicons import load_lexicons

WORK_DIR = Path(__file__).resolve().parent.parent.parent
ORIG_N200 = WORK_DIR / "out_orig_n200.csv"
ORIG_N1000 = WORK_DIR / "out_orig_n1000.csv"
CORPUS_N200 = WORK_DIR / "corpus_pydoc" / "n200"


def test_hu_liu_uses_sets_and_legacy_nwords_denominator() -> None:
    lex = load_lexicons()
    assert isinstance(lex.lu_hui_positive, frozenset)
    assert isinstance(lex.lu_hui_negative, frozenset)
    eng = SeanceEngine(lex, mode="legacy")
    # "not" drops "good" from neg_3, but nwords denominator stays raw doc length (3).
    nwords, vals = eng.score_text("good not good")
    assert nwords == 3
    # Find hu_liu_pos_nwords and hu_liu_pos_nwords_neg_3
    idx_all = eng.header.index("hu_liu_pos_nwords") - 2
    idx_neg = eng.header.index("hu_liu_pos_nwords_neg_3") - 2
    assert vals[idx_all] == 2 / 3
    assert vals[idx_neg] == 1 / 3


def test_listdict_inverted_index_no_double_count_with_lemma() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    # Pick a word where both word and lemma are in Positiv_GI (e.g. "achieved" -> lemma "achieve")
    # Verify each occurrence counts at most once per category.
    assert "achieve" in lex.gi_dict["Positiv_GI"]
    assert lex.lemma_dict.get("achieved") == "achieve"
    _, vals = eng.score_text("achieved achieved")
    idx_pos = eng.header.index("Positiv_GI") - 2
    assert vals[idx_pos] == 1.0


def test_legacy_matches_original_n200_bytes(tmp_path: Path) -> None:
    out_csv = tmp_path / "fast_n200.csv"
    n, _ = process_directory(CORPUS_N200, out_csv, mode="legacy")
    assert n == 200
    assert out_csv.read_bytes() == ORIG_N200.read_bytes()
