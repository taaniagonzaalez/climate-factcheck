"""
Configuration: every path and parameter of the pipeline, in one place.

No other module contains a number or a file name of its own. The three parameters that
decide the results were chosen on the development set in the notebooks and are final
(results/day4_config.json): POOL = 500 candidates from BM25 (day 2), TOP_K = 10 reranked
sentences per claim and TAU = 0.8 confidence cut-off (day 4).

DEVICE is "mps" (the Apple GPU) when it is available, otherwise "cpu".
All paths are built from the project root, so they work from any working directory.
"""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent

CLAIMS_PATH = ROOT / "data" / "claims.parquet"
PAIRS_PATH = ROOT / "data" / "pairs.parquet"
CORPUS_PATH = ROOT / "data" / "corpus.parquet"
RERANKER_DIR = ROOT / "models" / "reranker-ft"
VERDICT_DIR = ROOT / "models" / "verdict-ft"
INDEX_DIR = ROOT / "index" / "bm25"

POOL = 500
TOP_K = 10
TAU = 0.8

RERANKER_BATCH_SIZE = 128
VERDICT_BATCH_SIZE = 32
VERDICT_MAX_LENGTH = 256

LLM_MODEL = "qwen3:8b"
LLM_TEMPERATURE = 0
LLM_SEED = 42

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

SUPPORTS = "SUPPORTS"
REFUTES = "REFUTES"
NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
DISPUTED = "DISPUTED"
PAIR_LABELS = [SUPPORTS, REFUTES, NOT_ENOUGH_INFO]
CLAIM_LABELS = [SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED]
