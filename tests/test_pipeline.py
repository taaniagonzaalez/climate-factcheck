"""
Tests for the pipeline.

The cleaning and aggregation tests need no model and run in under a second. The last test
is a smoke test: it runs one claim through retrieval, reranking, verdict and aggregation
(detection switched off, so Ollama is not needed). It needs the two models in models/ and
the BM25 index built by scripts/build_index.py; the expected verdict comes from the day 4
notebook, where the same sentence was checked.

Run from the project root with:  python tests/test_pipeline.py
The tests are plain functions whose names start with "test_", so pytest also finds them
if it is installed. The first lines put the project root on Python's search path so that
"from src import ..." works when this file is started directly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.aggregation import aggregate, claim_verdict, counts_as_evidence
from src.cleaning import rule_clean


def test_clean_removes_links_and_mentions():
    """Links and @mentions disappear from the post."""
    assert rule_clean("@nasa says the ice is melting https://t.co/abc123") == "says the ice is melting"


def test_clean_splits_hashtags_into_words():
    """A hashtag keeps its words, separated where a capital letter starts."""
    assert rule_clean("Scary news #SeaLevelRise") == "Scary news Sea Level Rise"
    assert rule_clean("wake up #climatehoax") == "wake up climatehoax"


def test_clean_removes_emoji_and_extra_spaces():
    """Emoji are removed and repeated spaces collapse into one."""
    assert rule_clean("The planet   is warming 🌍🔥  fast") == "The planet is warming fast"


def test_clean_keeps_numbers_and_punctuation():
    """Numbers, percent signs, degrees and ordinary punctuation survive cleaning."""
    text = "Temperatures rose by 1.5°C (about 2.7 degrees); that's 10% more, isn't it?"
    assert rule_clean(text) == text


def test_aggregate_four_outcomes():
    """Each combination of pair labels gives the verdict defined by the rule."""
    assert aggregate({"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}) == "DISPUTED"
    assert aggregate({"SUPPORTS", "NOT_ENOUGH_INFO"}) == "SUPPORTS"
    assert aggregate({"REFUTES"}) == "REFUTES"
    assert aggregate({"NOT_ENOUGH_INFO"}) == "NOT_ENOUGH_INFO"
    assert aggregate(set()) == "NOT_ENOUGH_INFO"


def test_counts_as_evidence_uses_the_cut_off():
    """A pair counts only when it takes a side and its confidence reaches tau."""
    assert counts_as_evidence("SUPPORTS", 0.80, 0.8)
    assert counts_as_evidence("REFUTES", 0.95, 0.8)
    assert not counts_as_evidence("SUPPORTS", 0.79, 0.8)
    assert not counts_as_evidence("NOT_ENOUGH_INFO", 0.99, 0.8)


def test_claim_verdict_ignores_low_confidence_pairs():
    """A pair below the cut-off cannot change the claim's verdict."""
    labels = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    assert claim_verdict(labels, [0.9, 0.5, 0.9], 0.8) == "SUPPORTS"
    assert claim_verdict(labels, [0.9, 0.9, 0.9], 0.8) == "DISPUTED"
    assert claim_verdict(labels, [0.5, 0.5, 0.9], 0.8) == "NOT_ENOUGH_INFO"
    assert claim_verdict(labels, [0.5, 0.5, 0.9], 0.0) == "DISPUTED"


def test_smoke_pipeline_without_detection():
    """One claim goes through stages 2 to 6 and comes back with a verdict and ten sentences."""
    from src.pipeline import check_post

    result = check_post("Sea levels have not risen in the last hundred years.", detect=False)
    assert result.checkable
    assert result.claim == "Sea levels have not risen in the last hundred years."
    assert result.verdict == "REFUTES"
    assert len(result.evidence) == config.TOP_K
    assert all(0.0 <= row["confidence"] <= 1.0 for row in result.evidence)
    assert any(row["counted"] for row in result.evidence)


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print("passed:", name)
    print(f"{len(tests)} tests passed")
