"""
Reproduce the reference results of the project on the 308 test claims.

Each test claim goes through check_claim (stages 3 to 6: BM25 with POOL candidates,
reranking to TOP_K, verdict per pair, aggregation with TAU). The input is the original
claim text of the benchmark: no detection and no cleaning, exactly as in the day 4 notebook.

Four numbers are reported next to the values measured in the notebooks (EXPECTED):
- accuracy: share of claims that received the correct verdict (four possible verdicts).
- macro-F1: the F1 score of each of the four verdicts, averaged with equal weight.
- retrieval hit rate @TOP_K: among the claims that have evidence (true verdict other than
  NOT_ENOUGH_INFO), the share where at least one sentence the annotators marked as
  SUPPORTS or REFUTES for that claim is among the TOP_K retrieved sentences.
- seconds per claim: average time of stages 3 to 6, models already loaded.

A difference of up to TOLERANCE is normal (batching, floating point). A larger one means
the code no longer behaves like the notebooks.

The accuracy is pessimistic by construction: a claim is labelled NOT_ENOUGH_INFO when its
five judged sentences contain no evidence, so finding real evidence elsewhere in the
corpus is scored as an error.

Run from the project root with:  python scripts/evaluate.py     (takes about four minutes)
The first lines put the project root on Python's search path so that "from src import ..."
works when this file is started directly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src import config, data, pipeline

EXPECTED = {"accuracy": 0.490, "macro_f1": 0.434, "retrieval_hit_rate": 0.559}
EXPECTED_SECONDS = 0.7
TOLERANCE = 0.005


def judged_evidence() -> dict:
    """Return, for each claim_id, a dictionary from evidence doc_id to the annotators' label."""
    pairs = data.load_pairs()
    return {claim_id: dict(zip(group["evidence_id"], group["label"])) for claim_id, group in pairs.groupby("claim_id")}


def found_judged_evidence(evidence: list[dict], judged: dict) -> bool:
    """Return True when a retrieved sentence was marked SUPPORTS or REFUTES by the annotators."""
    return any(judged.get(row["doc_id"]) in (config.SUPPORTS, config.REFUTES) for row in evidence)


def main() -> None:
    """Run the pipeline on the test claims and print the four numbers next to the expected ones."""
    claims = data.load_claims()
    test = claims[claims["split"] == "test"]
    judged = judged_evidence()
    pipeline.load_models()

    gold, predicted, hits, seconds = [], [], [], []
    for claim_id, claim, claim_label in tqdm(zip(test["claim_id"], test["claim"], test["claim_label"]),
                                             total=len(test), desc="test claims"):
        result = pipeline.check_claim(claim)
        gold.append(claim_label)
        predicted.append(result.verdict)
        seconds.append(sum(result.timings.values()))
        if claim_label != config.NOT_ENOUGH_INFO:
            hits.append(found_judged_evidence(result.evidence, judged.get(claim_id, {})))

    measured = {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, labels=config.CLAIM_LABELS, average="macro", zero_division=0),
        "retrieval_hit_rate": sum(hits) / len(hits),
    }

    print(f"\n{len(test)} test claims, {len(hits)} of them with evidence | "
          f"pool {config.POOL}, k {config.TOP_K}, tau {config.TAU}\n")
    print(f"{'metric':<22}{'expected':>10}{'measured':>10}   result")
    for name, expected in EXPECTED.items():
        result = "reproduced" if abs(measured[name] - expected) <= TOLERANCE else "DIFFERENT"
        print(f"{name:<22}{expected:>10.3f}{measured[name]:>10.3f}   {result}")
    print(f"{'seconds_per_claim':<22}{EXPECTED_SECONDS:>10.1f}{sum(seconds) / len(seconds):>10.2f}   (depends on the machine)")


if __name__ == "__main__":
    main()
