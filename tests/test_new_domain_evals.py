import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))

evals = pytest.importorskip("new_domain_evals")


def test_duplicates_catch_exact_and_mostly_shared_items_only():
    reference = ["What is the boiling point of water at sea level in degrees Celsius under standard pressure conditions today"]
    texts = [
        "what is the BOILING point of water at sea level, in degrees celsius under standard pressure conditions today",
        "What is the boiling point of water at sea level in degrees Celsius under standard pressure conditions on Mars please",
        "A completely different question about the melting point of iron in kelvin at high pressure in the mantle",
    ]
    assert evals.duplicates(texts, reference) == {0, 1}


def test_gpqa_split_separates_the_stem_from_four_options():
    stem, options = evals.gpqa_split("Which?\n\na) x\nb) y\n\nA. d\nB. a\nC. b\nD. c")
    assert stem == "Which?\n\na) x\nb) y"
    assert options == ["d", "a", "b", "c"]


def test_stratified_takes_the_same_count_per_field_reproducibly():
    rows = [{"f": f, "i": i} for f in "abc" for i in range(10)]
    first = evals.stratified(rows, "f", ("a", "c"), 3, 0)
    assert [r["f"] for r in first] == ["a"] * 3 + ["c"] * 3
    assert first == evals.stratified(rows, "f", ("a", "c"), 3, 0)


stages = pytest.importorskip("build_new_stages")


def test_new_stage_rows_follow_the_existing_stage_schema():
    r = stages.row("medical", 3, "Q?", "B", "medqa-train-7")
    assert r["domain"] == r["ability"] == "medical" and r["data_source"] == "latent_mopd_medical"
    assert r["prompt"] == [{"role": "user", "content": "Q?"}]
    assert r["reward_model"] == {"ground_truth": "B", "style": "rule"} and r["extra_info"]["index"] == "medical-3"
