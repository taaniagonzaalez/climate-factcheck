"""
Stage 3: first-stage retrieval.

Finds the POOL (config.py) corpus sentences that share the most important words with the
claim. This stage must be fast, because it looks at all 354,973 sentences; the slower and
more accurate reranker (stage 4) then only has to read the candidates returned here.

Method: BM25, a word-matching score that gives more weight to rare words, from the bm25s
library. Text is lowercased, English stopwords are removed and words are stemmed
("rising" and "rise" become the same token). The claim must be tokenised exactly like the
corpus, so both go through the same private function.

Building the index takes noticeable time, so it is built once by scripts/build_index.py,
saved in INDEX_DIR (config.py) and loaded from there afterwards. The loaded index is kept
in memory (functools.lru_cache). If the corpus ever changes, the index must be rebuilt.

A sentence is identified by its position (row number) in the corpus table of data.py.
"""

from functools import lru_cache

import bm25s
import numpy as np
import Stemmer

from src import config, data


def _tokenize(texts: list[str]):
    """Return the texts as BM25 tokens: lowercased, without English stopwords, stemmed."""
    return bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False)


def build_index() -> None:
    """Build the BM25 index over the whole corpus and save it in config.INDEX_DIR."""
    index = bm25s.BM25()
    index.index(_tokenize(data.corpus_texts()))
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index.save(config.INDEX_DIR)


@lru_cache(maxsize=1)
def load_index() -> bm25s.BM25:
    """Return the saved BM25 index, loading it from disk the first time it is needed."""
    if not (config.INDEX_DIR / "params.index.json").exists():
        raise FileNotFoundError(
            f"The BM25 index was not found in {config.INDEX_DIR}. "
            "Build it once with:  python scripts/build_index.py"
        )
    return bm25s.BM25.load(config.INDEX_DIR, show_progress=False)


def search(query: str, k: int) -> np.ndarray:
    """Return the corpus positions of the k sentences that best match the query, best first."""
    positions, scores = load_index().retrieve(_tokenize([query]), k=k, show_progress=False)
    return positions[0]
