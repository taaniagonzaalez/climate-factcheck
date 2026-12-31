# Climate fact-checking pipeline

Given a social media post about climate, the system decides whether it contains a checkable claim, retrieves evidence sentences from a Wikipedia-based corpus, labels each claim-sentence pair, and combines those labels into one verdict. It is meant to assist a human fact-checker, who reviews the verdict together with the evidence behind it. It is a research prototype for the Human Language Engineering course, built on the CLIMATE-FEVER dataset, and its accuracy is modest: read the Results section before trusting a verdict.

## Architecture

Seven stages, always in this order.

| # | Stage | Method | Parameters |
| --- | --- | --- | --- |
| 1 | Claim detection | LLM `qwen3:8b`, zero-shot, JSON output `{"checkable": bool}` | temperature 0, no reasoning |
| 2 | Cleaning | Regular-expression rules, no model | `rule_clean()` |
| 3 | First-stage retrieval | BM25 over `title + ". " + text` | top **500** candidates |
| 4 | Reranking | Fine-tuned cross-encoder `models/reranker-ft` | keep top **10** |
| 5 | Verdict per pair | Fine-tuned RoBERTa NLI model `models/verdict-ft`; premise = evidence text, hypothesis = claim | returns label + confidence |
| 6 | Aggregation | Rule over the 10 pairs; a pair counts as SUPPORTS/REFUTES only if confidence ≥ **0.8** | four claim verdicts |
| 7 | Output | Verdict + evidence table + per-stage timings | |

Aggregation rule:

- at least one SUPPORTS and at least one REFUTES → `DISPUTED`
- at least one SUPPORTS, no REFUTES → `SUPPORTS`
- at least one REFUTES, no SUPPORTS → `REFUTES`
- otherwise → `NOT_ENOUGH_INFO`

Tested and rejected, so not part of the pipeline: rewriting posts with the LLM, LLM verdicts, sending uncertain pairs to the LLM, LLM reasoning mode, a zero-shot NLI claim detector, dense retrieval. The experiments are in `notebooks/`.

## Setup

Everything is run from the project root (the folder that contains this file).

1. Activate the virtual environment:

   ```bash
   source .venv/bin/activate
   ```

2. Install the requirements. The existing `.venv` already has all of them, so this step is only for a new environment (see the environment note below first):

   ```bash
   pip install -r requirements.txt
   ```

3. Install [Ollama](https://ollama.com/download), start it, and download the model once:

   ```bash
   ollama pull qwen3:8b
   ```

4. Build the BM25 index once (about 10 seconds; it is saved in `index/bm25/`):

   ```bash
   python scripts/build_index.py
   ```

The data (`data/`) and the two fine-tuned models (`models/`) must be present; they are produced by the notebooks of days 1 to 3.

### Environment note: Streamlit and pyarrow

Streamlit 1.69.0 declares that it needs `pyarrow < 27`, and the project's `.venv` has `pyarrow 27.0.0`. To leave the environment of the experiments untouched, Streamlit was installed without changing pyarrow. The app works this way (every screen was exercised with Streamlit's automated test harness), but `pip check` reports the mismatch, and running `pip install -r requirements.txt` inside the existing `.venv` would replace pyarrow 27.0.0 with 26.0.1. That replacement is harmless for this project: every `.parquet` file in `data/` and `results/` was read with both versions and the contents are identical.

## How to run

**Command line**

```bash
python scripts/check.py "lol sea levels have not risen in the last hundred years, stop the panic #ClimateHoax"
python scripts/check.py --skip-detection "Arctic sea ice has been shrinking for decades"
```

`--skip-detection` skips stage 1, so it works when Ollama is not running.

**Web interface**

```bash
streamlit run app.py
```

Paste a post (or press one of the three example buttons) and press "Check". The page shows the detection outcome, the cleaned claim, the verdict, the evidence table with the sentences that counted towards the verdict highlighted, and the time per stage. The option "Skip claim detection" makes the app usable without Ollama.

**Evaluation** (about four minutes; reproduces the numbers in Results)

```bash
python scripts/evaluate.py
```

**Tests**

```bash
python tests/test_pipeline.py
```

Seven tests need no model; the last one runs one claim through the pipeline and needs the models and the index.

## What each file does

| File | Purpose |
| --- | --- |
| `src/__init__.py` | Makes `src` a package and switches on the CPU fallback for the Apple GPU before PyTorch is imported |
| `src/config.py` | All paths and parameters in one place: `POOL`, `TOP_K`, `TAU`, model names, device |
| `src/data.py` | Loads the claims, pairs and corpus tables and builds the corpus text list |
| `src/llm.py` | One helper that asks the local LLM a question and gets a JSON answer back |
| `src/detection.py` | Stage 1: `is_checkable(post)` says whether the post contains a checkable claim |
| `src/cleaning.py` | Stage 2: `rule_clean(post)` removes links, mentions, hashtag signs and emoji |
| `src/retrieval.py` | Stage 3: builds, saves and loads the BM25 index; `search(query, k)` |
| `src/reranking.py` | Stage 4: `rerank(claim, candidate_positions)` orders the candidates with the cross-encoder |
| `src/verdict.py` | Stage 5: `predict(premises, claim)` returns a label and a confidence per sentence |
| `src/aggregation.py` | Stage 6: `aggregate(labels)` and `claim_verdict(pair_labels, confidences, tau)` |
| `src/pipeline.py` | Stage 7: `check_post(post, detect=True)` wires stages 1 to 6 and returns a `Result` |
| `scripts/build_index.py` | Builds the BM25 index once and saves it to disk |
| `scripts/check.py` | Command line: checks one post and prints every stage |
| `scripts/evaluate.py` | Reproduces the reference numbers on the test split |
| `app.py` | Streamlit web interface; only renders the `Result` |
| `tests/test_pipeline.py` | Tests for cleaning and aggregation, plus one smoke test of the pipeline |
| `notebooks/` | The five notebooks with the experiments behind every design decision |

## Results

Measured on the 308 test claims of CLIMATE-FEVER, using the original claim text as input (no detection, no cleaning), with pool 500, k 10 and tau 0.8. "Notebook" is the value from the day 4 notebook; "This code" is the output of `scripts/evaluate.py`.

| Metric | Notebook | This code |
| --- | --- | --- |
| Claim-level accuracy | 0.490 | 0.490 |
| Claim-level macro-F1 (4 labels) | 0.434 | 0.434 |
| Retrieval hit rate @10 (claims with evidence, n = 213) | 0.559 | 0.559 |
| Time per claim (retrieval + verdict) | about 0.7 s | 0.63 s |

In plain words: about half of the claims receive the correct verdict. Wrong verdicts are mostly "not enough information" or an over-reading of weak evidence; the opposite verdict (a supported claim called refuted, or the reverse) is rare, about 5% of those claims.

The accuracy is pessimistic by construction. A claim is labelled NOT_ENOUGH_INFO in the benchmark when its five judged sentences contain no evidence, so when the system finds real evidence in a sentence nobody judged, it is scored as an error.

## Limitations

- **Wikipedia evidence only.** The corpus is a fixed set of 354,973 sentences from 1,344 Wikipedia articles on climate topics. A claim about anything outside it cannot be checked.
- **Benchmark claims are news-style.** Performance drops on reworded posts: the retrieval hit rate falls from 0.559 to about 0.43 on synthetic social media posts. Those posts were generated by an LLM; real posts (sarcasm, missing context, images, several claims at once) were not tested.
- **The verdict stage is the main source of error.** Even with perfect evidence, the verdict model alone loses about 45 points of accuracy; imperfect retrieval costs a further 6.
- **English only.**
- **Detection was measured on posts written by the same LLM that detects them,** which flatters its result.
