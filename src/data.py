"""
Data loading: the three tables of the project and the corpus text list.

The dataset is CLIMATE-FEVER: 1,535 claims, each with 5 Wikipedia sentences labelled
SUPPORTS, REFUTES or NOT_ENOUGH_INFO, split by claim into train / dev / test.
- claims: one row per claim (claim_id, claim, claim_label, split).
- pairs: one row per claim-sentence pair judged by the annotators.
- corpus: 354,973 Wikipedia sentences (doc_id, title, text, labelled). These are the
  judged sentences plus the other sentences of the same articles, which act as distractors.

Every stage refers to a corpus sentence by its position (row number) in the corpus table.
The text that is searched, reranked and given to the verdict model is always
title + ". " + text, because the article title often names the subject that the sentence
itself only refers to as "it".

The corpus is read once and kept in memory (functools.lru_cache). Paths: CLAIMS_PATH,
PAIRS_PATH and CORPUS_PATH in config.py.
"""

from functools import lru_cache

import pandas as pd

from src import config


def load_claims() -> pd.DataFrame:
    """Return the claims table: claim_id, claim, claim_label, split."""
    return pd.read_parquet(config.CLAIMS_PATH)


def load_pairs() -> pd.DataFrame:
    """Return the table of claim-sentence pairs judged by the annotators."""
    return pd.read_parquet(config.PAIRS_PATH)


@lru_cache(maxsize=1)
def load_corpus() -> pd.DataFrame:
    """Return the corpus table (doc_id, title, text, labelled), with row number = position."""
    return pd.read_parquet(config.CORPUS_PATH).reset_index(drop=True)


@lru_cache(maxsize=1)
def corpus_texts() -> list[str]:
    """Return the searchable text of every corpus sentence, in corpus order."""
    corpus = load_corpus()
    return (corpus["title"] + ". " + corpus["text"]).tolist()
