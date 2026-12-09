"""Tests for opt-in --mode corrected, --with-coverage, RFC 4180 CSV, and --diff-report."""
import csv
from pathlib import Path

from seance_fast.engine import SeanceEngine, process_corpus
from seance_fast.lexicons import load_lexicons

WORK_DIR = Path(__file__).resolve().parent.parent.parent
ORIG_N200 = WORK_DIR / "out_orig_n200.csv"
CORPUS_N200 = WORK_DIR / "corpus_pydoc" / "n200"


def test_corrected_sentence_boundary_stops_negation() -> None:
    lex = load_lexicons()
    eng_leg = SeanceEngine(lex, mode="legacy")
    eng_cor = SeanceEngine(lex, mode="corrected")

    sample = "not happy. good awesome"
    _, v_leg = eng_leg.score_text(sample)
    _, v_cor = eng_cor.score_text(sample)

    idx_pos_n3 = eng_leg.header.index("hu_liu_pos_nwords_neg_3") - 2
    # Legacy drops "happy", "good", and "awesome" across the period (0 hits).
    assert v_leg[idx_pos_n3] == 0.0
    # Corrected resets at ".", keeping "good" and "awesome" (2/2 tokens in neg_3_text).
    assert v_cor[idx_pos_n3] == 1.0


def test_corrected_sentic_true_ngram_and_no_end_cascade() -> None:
    lex = load_lexicons()
    eng_cor = SeanceEngine(lex, mode="corrected")
    # "a lot of fun" is a true 4-token concept in senticnet_data.txt; followed by 1-word "happy".
    _, vals = eng_cor.score_text("a lot of fun happy")
    idx_p = eng_cor.header.index("pleasantness") - 2
    expected_p = (0.814 + float(lex.pleasantness["happy"])) / 2
    assert vals[idx_p] == expected_p


def test_corrected_unified_nt_negator_and_huliu_slice_denominator() -> None:
    lex = load_lexicons()
    eng_cor = SeanceEngine(lex, mode="corrected")
    # "haven't" ends in n't and negates "good"; "awesome" is 4 tokens after? "haven't" drops next 3:
    # token 0: haven't (negator -> drops 0,1,2,3 -> drops haven't, good, fine, ok); "awesome" at index 4 survives.
    _, vals = eng_cor.score_text("haven't good fine ok awesome")
    idx_n3 = eng_cor.header.index("hu_liu_pos_nwords_neg_3") - 2
    # neg_3_text has length 1 ("awesome"), so corrected mode divides 1 / 1 = 1.0 (not 1 / 5).
    assert vals[idx_n3] == 1.0


def test_corrected_rfc4180_csv_quoting_for_comma_filename(tmp_path: Path) -> None:
    in_dir = tmp_path / "docs"
    in_dir.mkdir()
    (in_dir / "a,b.txt").write_text("happy wonderful day", encoding="utf-8")
    out_csv = tmp_path / "corr.csv"
    n, _ = process_corpus(in_dir, out_csv, mode="corrected")
    assert n == 1
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert len(rows[0]) == 498
    assert len(rows[1]) == 498
    assert rows[1][0] == "a,b.txt"


def test_with_coverage_vacuously_true_guard() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="corrected", families="galc,anew,sentic,huliu", include_neg3=False, with_coverage=True)
    _, zero_vals = eng.score_text("xyzzy plugh qwertyuiop")
    _, hit_vals = eng.score_text("admiration happy wonderful")
    # Last 4 columns are galc_hits, anew_hits, sentic_hits, hu_liu_hits
    assert zero_vals[-4:] == [0, 0, 0, 0]
    assert all(h > 0 for h in hit_vals[-4:])


def test_diff_report_and_legacy_untouched(tmp_path: Path) -> None:
    out_corr = tmp_path / "corr_n200.csv"
    rep = tmp_path / "diff.txt"
    process_corpus(CORPUS_N200, out_corr, mode="corrected", workers=2, diff_report=rep)
    text = rep.read_text(encoding="utf-8")
    assert "docs=200" in text
    assert "columns_with_any_diff=" in text

    out_leg = tmp_path / "leg_n200.csv"
    process_corpus(CORPUS_N200, out_leg, mode="legacy")
    assert out_leg.read_bytes() == ORIG_N200.read_bytes()
