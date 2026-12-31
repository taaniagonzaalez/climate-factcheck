"""
Build the BM25 index (stage 3) once and save it to disk.

The index covers all 354,973 corpus sentences. Building it takes noticeable time, so the
pipeline never builds it on its own: retrieval.py loads the saved copy from INDEX_DIR
(config.py). Run this script once after setting up the project, and again only if
data/corpus.parquet changes.

Run from the project root with:  python scripts/build_index.py
The first lines put the project root on Python's search path so that "from src import ..."
works when this file is started directly.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, retrieval


def main() -> None:
    """Build the index, save it and report where it is and how long it took."""
    print("Building the BM25 index over the corpus. This takes a moment...")
    start = time.perf_counter()
    retrieval.build_index()
    print(f"Index saved in {config.INDEX_DIR} ({time.perf_counter() - start:.0f} s).")


if __name__ == "__main__":
    main()
