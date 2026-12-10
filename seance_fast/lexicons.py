"""Lexicon loading and lookup structures for seance_fast."""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


def default_data_dir() -> Path:
    """Locate original/data_files relative to this package, executable, or CWD."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_root.parent / "original" / "data_files",
        pkg_root / "data_files",
        Path("original/data_files"),
        Path("data_files"),
    ]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([
            exe_dir / "data_files",
            exe_dir / "original" / "data_files",
            exe_dir.parent / "original" / "data_files",
            exe_dir.parent.parent / "original" / "data_files",
        ])
    for cand in candidates:
        if cand.is_dir() and (cand / "affective_list.txt").is_file():
            return cand
    raise FileNotFoundError("Could not locate SEANCE data_files directory; pass --data-dir explicitly.")


def _dict_builder(lines: list[str], col: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in lines:
        if line[0] == "#":
            continue
        entries = line.split("\t")
        out[entries[0]] = entries[col]
    return out


# Exact key ordering from SEANCE_1_2_0.py lines 693-730, 737-746, 826-944, 951-1013.
GALC_KEYS = [
    "Admiration/Awe_GALC", "Amusement_GALC", "Anger_GALC", "Anxiety_GALC",
    "Beingtouched_GALC", "Boredom_GALC", "Compassion_GALC", "Contempt_GALC",
    "Contentment_GALC", "Desperation_GALC", "Disappointment_GALC", "Disgust_GALC",
    "Dissatisfaction_GALC", "Envy_GALC", "Fear_GALC", "Feelinglove_GALC",
    "Gratitude_GALC", "Guilt_GALC", "Happiness_GALC", "Hatred_GALC",
    "Hope_GALC", "Humility_GALC", "Interest/Enthusiasm_GALC", "Irritation_GALC",
    "Jealousy_GALC", "Joy_GALC", "Longing_GALC", "Lust_GALC",
    "Pleasure/Enjoyment_GALC", "Pride_GALC", "Relaxation/Serenity_GALC", "Relief_GALC",
    "Sadness_GALC", "Shame_GALC", "Surprise_GALC", "Tension/Stress_GALC",
    "Positive_GALC", "Negative_GALC",
]

NRC_KEYS = [
    "Anger_NRC", "Anticipation_NRC", "Disgust_NRC", "Fear_NRC", "Joy_NRC",
    "Negative_NRC", "Positive_NRC", "Sadness_NRC", "Surprise_NRC", "Trust_NRC",
]

GI_KEYS = [
    "Positiv_GI", "Negativ_GI", "Pstv_GI", "Affil_GI", "Ngtv_GI", "Hostile_GI",
    "Strong_GI", "Power_GI", "Weak_GI", "Submit_GI", "Active_GI", "Passive_GI",
    "Pleasur_GI", "Pain_GI", "Feel_GI", "Arousal_GI", "Emot_GI", "Virtue_GI",
    "Vice_GI", "Ovrst_GI", "Undrst_GI", "Academ_GI", "Doctrin_GI", "Econ_2_GI",
    "Exch_GI", "Econ_GI", "Exprsv_GI", "Legal_GI", "Milit_GI", "Polit_2_GI",
    "Polit_GI", "Relig_GI", "Role_GI", "Coll_GI", "Work_GI", "Ritual_GI",
    "Socrel_GI", "Race_GI", "Kin_2_GI", "Male_GI", "Female_GI", "Nonadlt_GI",
    "Hu_GI", "Ani_GI", "Place_GI", "Social_GI", "Region_GI", "Route_GI",
    "Aquatic_GI", "Land_GI", "Sky_GI", "Object_GI", "Tool_GI", "Food_GI",
    "Vehicle_GI", "Bldgpt_GI", "Comnobj_GI", "Natobj_GI", "Bodypt_GI",
    "Comform_GI", "Com_GI", "Say_GI", "Need_GI", "Goal_GI", "Try_GI",
    "Means_GI", "Persist_GI", "Complet_GI", "Fail_GI", "Natrpro_GI", "Begin_GI",
    "Vary_GI", "Increas_GI", "Decreas_GI", "Finish_GI", "Stay_GI", "Rise_GI",
    "Exert_GI", "Fetch_GI", "Travel_GI", "Fall_GI", "Think_GI", "Know_GI",
    "Causal_GI", "Ought_GI", "Perceiv_GI", "Compare_GI", "Eval_2_GI", "Eval_GI",
    "Solve_GI", "Abs_2_GI", "Abs_GI", "Quality_GI", "Quan_GI", "Numb_GI",
    "Ord_GI", "Card_GI", "Freq_GI", "Dist_GI", "Time_2_GI", "Time_GI",
    "Space_GI", "Pos_GI", "Dim_GI", "Rel_GI", "Color_GI", "Self_GI", "Our_GI",
    "You_GI", "Name_GI", "Yes_GI", "No_GI", "Negate_GI", "Intrj_GI", "Iav_GI",
    "Dav_GI", "Sv_GI", "Ipadj_GI", "Indadj_GI",
]

LASSWELL_KEYS = [
    "Powgain_Lasswell", "Powloss_Lasswell", "Powends_Lasswell", "Powaren_Lasswell",
    "Powcon_Lasswell", "Powcoop_Lasswell", "Powaupt_Lasswell", "Powpt_Lasswell",
    "Powdoct_Lasswell", "Powauth_Lasswell", "Powoth_Lasswell", "Powtot_Lasswell",
    "Rcethic_Lasswell", "Rcrelig_Lasswell", "Rcgain_Lasswell", "Rcloss_Lasswell",
    "Rcends_Lasswell", "Rctot_Lasswell", "Rspgain_Lasswell", "Rsploss_Lasswell",
    "Rspoth_Lasswell", "Rsptot_Lasswell", "Affgain_Lasswell", "Affloss_Lasswell",
    "Affpt_Lasswell", "Affoth_Lasswell", "Afftot_Lasswell", "Wltpt_Lasswell",
    "Wlttran_Lasswell", "Wltoth_Lasswell", "Wlttot_Lasswell", "Wlbgain_Lasswell",
    "Wlbloss_Lasswell", "Wlbphys_Lasswell", "Wlbpsyc_Lasswell", "Wlbpt_Lasswell",
    "Wlbtot_Lasswell", "Enlgain_Lasswell", "Enlloss_Lasswell", "Enlends_Lasswell",
    "Enlpt_Lasswell", "Enloth_Lasswell", "Enltot_Lasswell", "Sklasth_Lasswell",
    "Sklpt_Lasswell", "Skloth_Lasswell", "Skltot_Lasswell", "Trngain_Lasswell",
    "Trnloss_Lasswell", "Tranlw_Lasswell", "Meanslw_Lasswell", "Endslw_Lasswell",
    "Arenalw_Lasswell", "Ptlw_Lasswell", "Nation_Lasswell", "Anomie_Lasswell",
    "Negaff_Lasswell", "Posaff_Lasswell", "Surelw_Lasswell", "If_Lasswell",
    "Notlw_Lasswell", "Timespc_Lasswell", "formlw_Lasswell",
]

ALL_LISTDICT_KEYS = NRC_KEYS + GI_KEYS + LASSWELL_KEYS
NRC_SLICE = slice(0, len(NRC_KEYS))
GI_SLICE = slice(len(NRC_KEYS), len(NRC_KEYS) + len(GI_KEYS))
LASSWELL_SLICE = slice(len(NRC_KEYS) + len(GI_KEYS), len(ALL_LISTDICT_KEYS))


@dataclass
class LexiconBundle:
    data_dir: Path
    affect_dict: dict[str, list[str]]
    galc_patterns: tuple[tuple[re.Pattern[str], ...], ...]
    galc_exact_map: dict[str, tuple[tuple[int, int], ...]]
    galc_prefix_trie: dict
    galc_special_patterns: tuple[tuple[int, str, re.Pattern[str]], ...]
    gi_dict: dict[str, set[str]]
    listdict_index: dict[str, tuple[int, ...]]
    lemma_dict: dict[str, str]
    valence: dict[str, str]
    arousal: dict[str, str]
    dominance: dict[str, str]
    anew_effective: dict[str, tuple[float, float, float]]
    pleasantness: dict[str, str]
    attention: dict[str, str]
    sensitivity: dict[str, str]
    aptitude: dict[str, str]
    polarity: dict[str, str]
    sentic_table: dict[str, tuple[float, float, float, float, float]]
    sentic_multi_starts: frozenset[str]
    lu_hui_positive: frozenset[str]
    lu_hui_negative: frozenset[str]
    vader_lexicon_path: Path
    vader_emoji_path: Path


def load_lexicons(data_dir: str | os.PathLike[str] | None = None) -> LexiconBundle:
    d = Path(data_dir) if data_dir is not None else default_data_dir()

    affect_raw = (d / "affective_list.txt").read_text(encoding="utf-8")
    affect_raw = re.sub("\t\t", "", affect_raw)
    affect_raw = re.sub("\t\n", "\n", affect_raw)
    affect_raw = re.sub(" \t", "\t", affect_raw)
    affect_raw = re.sub(" \n", "\n", affect_raw)
    affect_dict: dict[str, list[str]] = {}
    for line in affect_raw.split("\n"):
        entries = line.split("\t")
        affect_dict[entries[0]] = entries[1:]

    galc_patterns_list: list[tuple[re.Pattern[str], ...]] = []
    galc_exact_counts: dict[str, dict[int, int]] = {}
    galc_prefix_counts: dict[str, dict[int, int]] = {}
    galc_special_list: list[tuple[int, str, re.Pattern[str]]] = []
    ascii_alpha_re = re.compile(r"^[A-Za-z]+$")

    for cat_idx, key in enumerate(GALC_KEYS):
        pats = []
        for item in affect_dict[key]:
            if item == "":
                continue
            if item[-1] == "*":
                stem = item[:-1]
                pats.append(re.compile(r"\b" + stem + r".*?\b", re.IGNORECASE))
                if ascii_alpha_re.match(stem):
                    low = stem.lower()
                    d_cat = galc_prefix_counts.setdefault(low, {})
                    d_cat[cat_idx] = d_cat.get(cat_idx, 0) + 1
                else:
                    galc_special_list.append(
                        (cat_idx, stem.lower(), re.compile(r"\b" + stem + r".*?\b", re.IGNORECASE))
                    )
            else:
                pats.append(re.compile(r"\b" + item + r"\b", re.IGNORECASE))
                if ascii_alpha_re.match(item):
                    low = item.lower()
                    d_cat = galc_exact_counts.setdefault(low, {})
                    d_cat[cat_idx] = d_cat.get(cat_idx, 0) + 1
                else:
                    galc_special_list.append(
                        (cat_idx, item.lower(), re.compile(r"\b" + item + r"\b", re.IGNORECASE))
                    )
        galc_patterns_list.append(tuple(pats))
    galc_patterns = tuple(galc_patterns_list)
    galc_exact_map: dict[str, tuple[tuple[int, int], ...]] = {
        w: tuple(sorted(cats.items())) for w, cats in galc_exact_counts.items()
    }
    galc_prefix_trie: dict = {}
    for stem, cats in galc_prefix_counts.items():
        node = galc_prefix_trie
        for ch in stem:
            nxt = node.get(ch)
            if nxt is None:
                nxt = {}
                node[ch] = nxt
            node = nxt
        node[None] = tuple(sorted(cats.items()))
    galc_special_patterns = tuple(galc_special_list)

    gi_lines = (d / "inquirerbasic.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    gi_dict: dict[str, set[str]] = {}
    for line in gi_lines:
        entries = line.split("\t")
        gi_dict[entries[0]] = set(entries[1:])

    lemma_lines = (d / "e_lemma_py_format_lower.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    lemma_dict: dict[str, str] = {}
    for line in lemma_lines:
        if line[0] == "#":
            continue
        entries = line.split()
        for word in entries:
            lemma_dict[word] = entries[0]

    anew_lines = (d / "affective_norms.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    sentic_lines = (d / "senticnet_data.txt").read_text(encoding="utf-8").splitlines(keepends=True)

    valence = _dict_builder(anew_lines, 1)
    arousal = _dict_builder(anew_lines, 2)
    dominance = _dict_builder(anew_lines, 3)
    anew_base = {
        k: (float(valence[k]), float(arousal[k]), float(dominance[k]))
        for k in valence
    }
    anew_effective: dict[str, tuple[float, float, float]] = dict(anew_base)
    for w, lem in lemma_dict.items():
        if w not in anew_effective and lem in anew_base:
            anew_effective[w] = anew_base[lem]

    pleasantness = _dict_builder(sentic_lines, 1)
    attention = _dict_builder(sentic_lines, 2)
    sensitivity = _dict_builder(sentic_lines, 3)
    aptitude = _dict_builder(sentic_lines, 4)
    polarity = _dict_builder(sentic_lines, 5)
    sentic_table = {
        k: (
            float(pleasantness[k]),
            float(attention[k]),
            float(sensitivity[k]),
            float(aptitude[k]),
            float(polarity[k]),
        )
        for k in pleasantness
    }
    sentic_multi_starts = frozenset(k.split(" ", 1)[0] for k in sentic_table if " " in k)

    lu_hui_positive = frozenset((d / "positive_words.txt").read_text(encoding="utf-8").split("\n"))
    lu_hui_negative = frozenset((d / "negative_words.txt").read_text(encoding="utf-8").split("\n"))

    # Precompute inverted index: token -> tuple of category indices in ALL_LISTDICT_KEYS,
    # folding in lemma fallback while never double-counting a token within the same category.
    word_to_cats: dict[str, set[int]] = {}
    for cat_idx, key in enumerate(ALL_LISTDICT_KEYS):
        for w in gi_dict[key]:
            s = word_to_cats.get(w)
            if s is None:
                word_to_cats[w] = {cat_idx}
            else:
                s.add(cat_idx)

    listdict_index: dict[str, tuple[int, ...]] = {}
    for w in set(word_to_cats) | set(lemma_dict):
        cats = set(word_to_cats.get(w, ()))
        lem = lemma_dict.get(w)
        if lem is not None and lem in word_to_cats:
            cats |= word_to_cats[lem]
        if cats:
            listdict_index[w] = tuple(sorted(cats))

    return LexiconBundle(
        data_dir=d,
        affect_dict=affect_dict,
        galc_patterns=galc_patterns,
        galc_exact_map=galc_exact_map,
        galc_prefix_trie=galc_prefix_trie,
        galc_special_patterns=galc_special_patterns,
        gi_dict=gi_dict,
        listdict_index=listdict_index,
        lemma_dict=lemma_dict,
        valence=valence,
        arousal=arousal,
        dominance=dominance,
        anew_effective=anew_effective,
        pleasantness=pleasantness,
        attention=attention,
        sensitivity=sensitivity,
        aptitude=aptitude,
        polarity=polarity,
        sentic_table=sentic_table,
        sentic_multi_starts=sentic_multi_starts,
        lu_hui_positive=lu_hui_positive,
        lu_hui_negative=lu_hui_negative,
        vader_lexicon_path=d / "vader_lexicon.txt",
        vader_emoji_path=d / "emoji_utf8_lexicon.txt",
    )
