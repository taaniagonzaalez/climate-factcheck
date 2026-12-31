"""
Stage 7: the whole pipeline, and its output.

Wires the stages together in their fixed order and returns everything a human reviewer
needs to judge the answer: the verdict, the sentences behind it, and the time per stage.

    post -> [1 detection] -> [2 cleaning] -> [3 BM25 retrieval, POOL candidates]
         -> [4 reranking, keep TOP_K] -> [5 verdict per sentence]
         -> [6 aggregation with cut-off TAU] -> Result

Two entry points:
- check_claim(claim) runs stages 3 to 6 on a text that is already a clean claim. The
  evaluation uses it with the benchmark claims, which must not be altered by cleaning.
- check_post(post) is the entry point for social media text: it runs detection, stops
  there if the post has nothing to check, otherwise cleans the post and calls check_claim.
  With detect=False stage 1 is skipped and every post is treated as checkable; this is
  how the pipeline runs when Ollama is not available.

Detection reads the original post and the later stages read the cleaned text. A post
with no text left after cleaning (for example only emoji) is also reported as nothing to
check, because a search with no words would return arbitrary sentences.

In the Result, each evidence sentence has a "counted" flag. It is True when the sentence
actually took part in the verdict: its label is SUPPORTS or REFUTES and the confidence is
at least TAU. Ranks start at 1. Timings are in seconds, one entry per stage that ran.

POOL, TOP_K and TAU come from config.py. No model is loaded when this module is imported;
each one is loaded the first time it is used, or all at once with load_models().
"""

import time
from dataclasses import dataclass

from src import aggregation, cleaning, config, data, detection, reranking, retrieval, verdict


@dataclass
class Result:
    """Everything the pipeline found out about one post; the fields are described in the file header."""

    post: str
    checkable: bool
    claim: str | None
    verdict: str | None
    evidence: list[dict]
    timings: dict[str, float]


def load_models() -> None:
    """Load the corpus, the BM25 index and both models now, so that the first check is not slow."""
    data.corpus_texts()
    retrieval.load_index()
    reranking.load_reranker()
    verdict.load_verdict_model()


def check_claim(claim: str) -> Result:
    """Run retrieval, reranking, verdict and aggregation on a clean claim and return the Result."""
    corpus = data.load_corpus()
    texts = data.corpus_texts()
    timings = {}

    start = time.perf_counter()
    candidates = retrieval.search(claim, config.POOL)
    timings["retrieval"] = time.perf_counter() - start

    start = time.perf_counter()
    top_positions = reranking.rerank(claim, candidates)[:config.TOP_K]
    timings["reranking"] = time.perf_counter() - start

    start = time.perf_counter()
    labels, confidences = verdict.predict([texts[position] for position in top_positions], claim)
    timings["verdict"] = time.perf_counter() - start

    start = time.perf_counter()
    final_verdict = aggregation.claim_verdict(labels, confidences, config.TAU)
    timings["aggregation"] = time.perf_counter() - start

    evidence = [
        {
            "rank": rank,
            "doc_id": corpus["doc_id"].iloc[position],
            "title": corpus["title"].iloc[position],
            "text": corpus["text"].iloc[position],
            "label": label,
            "confidence": confidence,
            "counted": aggregation.counts_as_evidence(label, confidence, config.TAU),
        }
        for rank, (position, label, confidence) in enumerate(zip(top_positions, labels, confidences), start=1)
    ]
    return Result(post=claim, checkable=True, claim=claim, verdict=final_verdict,
                  evidence=evidence, timings=timings)


def check_post(post: str, detect: bool = True) -> Result:
    """Run the whole pipeline on a social media post; detect=False skips claim detection."""
    timings = {}

    if detect:
        start = time.perf_counter()
        checkable = detection.is_checkable(post)
        timings["detection"] = time.perf_counter() - start
        if not checkable:
            return Result(post=post, checkable=False, claim=None, verdict=None, evidence=[], timings=timings)

    start = time.perf_counter()
    claim = cleaning.rule_clean(post)
    timings["cleaning"] = time.perf_counter() - start

    if not claim:
        return Result(post=post, checkable=False, claim=None, verdict=None, evidence=[], timings=timings)

    result = check_claim(claim)
    return Result(post=post, checkable=True, claim=claim, verdict=result.verdict,
                  evidence=result.evidence, timings={**timings, **result.timings})
