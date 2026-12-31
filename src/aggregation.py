"""
Stage 6: aggregation.

Combines the verdicts of the retrieved claim-sentence pairs into one verdict for the claim.
A single claim can have evidence on both sides, so there are four possible outcomes:

- at least one SUPPORTS and at least one REFUTES  -> DISPUTED
- at least one SUPPORTS, no REFUTES               -> SUPPORTS
- at least one REFUTES, no SUPPORTS               -> REFUTES
- otherwise                                       -> NOT_ENOUGH_INFO

This is the rule that reproduces the dataset's own claim labels from its pair labels.
Its weakness is that one pair is enough to change the claim's verdict. A pair therefore
only counts as evidence when the verdict model's confidence is at least TAU (config.py);
below that it is treated as NOT_ENOUGH_INFO. The cut-off was chosen on the development
set because one false alarm among ten sentences is enough to change the claim's verdict.
"""

from src import config


def aggregate(labels: set[str]) -> str:
    """Return the claim verdict (SUPPORTS, REFUTES, DISPUTED or NOT_ENOUGH_INFO) for a set of pair labels."""
    has_supports = config.SUPPORTS in labels
    has_refutes = config.REFUTES in labels
    if has_supports and has_refutes:
        return config.DISPUTED
    if has_supports:
        return config.SUPPORTS
    if has_refutes:
        return config.REFUTES
    return config.NOT_ENOUGH_INFO


def counts_as_evidence(label: str, confidence: float, tau: float) -> bool:
    """Return True when a pair is SUPPORTS or REFUTES with confidence of at least tau."""
    return label in (config.SUPPORTS, config.REFUTES) and confidence >= tau


def claim_verdict(pair_labels: list[str], confidences: list[float], tau: float) -> str:
    """Return the claim verdict from the pair labels, ignoring pairs below the confidence cut-off tau."""
    counted = {
        label
        for label, confidence in zip(pair_labels, confidences)
        if counts_as_evidence(label, confidence, tau)
    }
    return aggregate(counted)
