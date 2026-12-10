"""Tests for opt-in modern addons (afinn, custom_vad, local-only ddr & zeroshot)."""
from pathlib import Path

import pytest

from seance_fast.engine import SeanceEngine
from seance_fast.lexicons import load_lexicons
from seance_fast.modern_addons import ModernAddonsRunner


def test_afinn_addon_and_empty_guard() -> None:
    lex = load_lexicons()
    eng = SeanceEngine(
        lex, mode="corrected", families="vader", include_neg3=False, addons="afinn"
    )
    assert eng.header[-3:] == ["afinn_sum", "afinn_mean", "afinn_hits"]

    _, vals_pos = eng.score_text("wonderful happy day")
    assert vals_pos[-1] >= 2
    assert vals_pos[-3] > 0.0

    _, vals_empty = eng.score_text("xyzzy plugh")
    assert vals_empty[-3:] == [0.0, 0.0, 0]


def test_custom_vad_tsv_with_lemma_fallback(tmp_path: Path) -> None:
    vad_tsv = tmp_path / "custom_vad.tsv"
    vad_tsv.write_text(
        "# comment\n"
        "word\tvalence\tarousal\tdominance\n"
        "achieve\t8.0\t6.0\t7.0\n"
        "calm\t7.5\t2.5\t6.5\n",
        encoding="utf-8",
    )
    lex = load_lexicons()
    eng = SeanceEngine(
        lex,
        mode="corrected",
        families="vader",
        include_neg3=False,
        custom_vad_path=vad_tsv,
    )
    assert eng.header[-4:] == [
        "custom_vad_valence",
        "custom_vad_arousal",
        "custom_vad_dominance",
        "custom_vad_hits",
    ]
    # "achieved" hits via lemma "achieve"; "unknownword" misses.
    _, vals = eng.score_text("achieved calm unknownword")
    assert vals[-1] == 2
    assert vals[-4] == pytest.approx((8.0 + 7.5) / 2)
    assert vals[-3] == pytest.approx((6.0 + 2.5) / 2)
    assert vals[-2] == pytest.approx((7.0 + 6.5) / 2)

    _, miss = eng.score_text("unknownword")
    assert miss[-4:] == [0.0, 0.0, 0.0, 0]


def test_ddr_and_zeroshot_fail_gracefully_without_download() -> None:
    runner = ModernAddonsRunner(
        addons=("ddr", "zeroshot"),
        ddr_model_id="nonexistent-org/nonexistent-ddr-model-xyz",
        zeroshot_model_id="nonexistent-org/nonexistent-zs-model-xyz",
    )
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        runner.score_ddr_batch(["hello world"])
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        runner.score_zeroshot_batch(["hello world"])
