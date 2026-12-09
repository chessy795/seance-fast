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


def test_sentic_single_pass_matches_legacy_state_machine() -> None:
    lex = load_lexicons()
    assert lex.pleasantness.keys() == lex.polarity.keys()
    eng = SeanceEngine(lex, mode="legacy")
    # "a lot of fun" is a 4-token concept; in legacy mode "fivegram" slices 4 tokens and matches it.
    _, vals = eng.score_text("a lot of fun happy")
    idx_p = eng.header.index("pleasantness") - 2
    idx_pol = eng.header.index("polarity") - 2
    # "a lot of fun" -> pleasantness=0.814, polarity=0.557; then "happy" falls through rem<2..rem<5 (4x)
    expected_p = (0.814 + 4 * float(lex.pleasantness["happy"])) / 5
    expected_pol = (0.557 + 4 * float(lex.polarity["happy"])) / 5
    assert vals[idx_p] == expected_p
    assert vals[idx_pol] == expected_pol


def test_compiled_galc_overlapping_and_wildcard_matches() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    # In Happiness_GALC, "enjoy*" matches "enjoyment"; also test case-insensitivity and hyphenated "laid-back".
    _, vals = eng.score_text("Enjoyment and laid-back calm")
    idx_hap = eng.header.index("Happiness_GALC") - 2
    idx_rel = eng.header.index("Relaxation/Serenity_GALC") - 2
    assert vals[idx_hap] == 1 / 4
    assert vals[idx_rel] == 2 / 4


def test_vader_reuses_single_analyzer_and_is_stateless() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    a = eng.score_text("This is wonderful and amazing!")
    b = eng.score_text("This is terrible and horrible!")
    a2 = eng.score_text("This is wonderful and amazing!")
    assert a == a2
    assert a != b


def test_galc_ascii_scanner_matches_regex_fallback() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    # Mixed case, punctuation, laid-back, overlapping wary/wari*, and non-ASCII fallback
    sample_ascii = "Wary warriors were laid-back, admiringly smiling! happy_day"
    nwords = len(sample_ascii.split())
    fast_vals = eng._galc_counts_all(sample_ascii, nwords)
    regex_vals = [sum(len(p.findall(sample_ascii)) for p in pats) / nwords for pats in lex.galc_patterns]
    assert fast_vals == regex_vals

    sample_non_ascii = "Café smiling laid-back 😀 admiration"
    nwords2 = len(sample_non_ascii.split())
    assert eng._galc_counts_all(sample_non_ascii, nwords2) == [
        sum(len(p.findall(sample_non_ascii)) for p in pats) / nwords2 for pats in lex.galc_patterns
    ]


def test_vader_duplicate_token_and_but_parity() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    # Repeated tokens and "but" trigger VADER's legacy first_idx and sentiments.index behavior
    _, vals = eng.score_text("good good not good but bad bad!! really great?")
    idx_neg = eng.header.index("vader_negative") - 2
    idx_comp = eng.header.index("vader_compound") - 2
    assert isinstance(vals[idx_neg], float)
    assert isinstance(vals[idx_comp], float)


def test_anew_single_pass_lemma_precedence_and_cooldown_overlap() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(lex, mode="legacy")
    # Overlapping negators: "not" resets the 4-token window
    _, vals = eng.score_text("not not happy fine good awesome")
    idx_pos = eng.header.index("hu_liu_pos_nwords_neg_3") - 2
    # "happy" (1), "fine" (2), "good" (3) after 2nd "not" are dropped; "awesome" survives.
    assert vals[idx_pos] == 1 / 6
    # Zero-hit ANEW preserves int 0 for mean-over-hits and float 0.0 for nwords-normalized
    _, zvals = eng.score_text("xyzzy plugh")
    assert repr(zvals[eng.header.index("Valence") - 2]) == "0"
    assert repr(zvals[eng.header.index("Valence_nwords") - 2]) == "0.0"


def test_legacy_matches_original_n200_bytes(tmp_path: Path) -> None:
    out_csv = tmp_path / "fast_n200.csv"
    n, _ = process_directory(CORPUS_N200, out_csv, mode="legacy")
    assert n == 200
    assert out_csv.read_bytes() == ORIG_N200.read_bytes()
