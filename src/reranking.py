"""
Stage 4: reranking.

Puts the POOL candidates found by BM25 in a better order, so that the TOP_K sentences that
go on to the verdict stage are the most relevant ones. BM25 only counts shared words; the
reranker reads the claim and the sentence together and scores how relevant the sentence is.

Model: a cross-encoder (sentence-transformers CrossEncoder) fine-tuned on the training
claims in the day 2 notebook and stored in RERANKER_DIR (config.py). It is much slower than
BM25, which is why it only sees the candidates and never the whole corpus. Candidates are
scored in batches of RERANKER_BATCH_SIZE on DEVICE.

The model is loaded the first time it is needed and then reused (functools.lru_cache).
This module returns all candidates in the new order; the pipeline keeps the first TOP_K.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder

from src import config, data


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    """Return the fine-tuned cross-encoder, loading it from disk the first time it is needed."""
    if not config.RERANKER_DIR.exists():
        raise FileNotFoundError(
            f"The reranker model was not found in {config.RERANKER_DIR}. "
            "It is created by notebooks/day2_reranker.ipynb."
        )
    return CrossEncoder(str(config.RERANKER_DIR), device=config.DEVICE)


def rerank(claim: str, candidate_positions: np.ndarray) -> np.ndarray:
    """Return the candidate corpus positions ordered from most to least relevant to the claim."""
    texts = data.corpus_texts()
    pairs = [(claim, texts[position]) for position in candidate_positions]
    scores = load_reranker().predict(pairs, batch_size=config.RERANKER_BATCH_SIZE, show_progress_bar=False)
    best_first = np.argsort(-np.asarray(scores).reshape(-1))
    return candidate_positions[best_first]
