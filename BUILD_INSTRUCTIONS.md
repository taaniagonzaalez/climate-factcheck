# Build instructions: climate fact-checking pipeline as Python modules + UI

You are helping a master's student turn a finished research prototype into a small, clean Python project. The experiments are done and the architecture is fixed. Your job is to move working code out of Jupyter notebooks into one module per pipeline stage, add a command-line entry point and a simple web UI, and verify that the refactored pipeline reproduces the notebook results.

**This is a refactor, not a redesign.** Do not change models, parameters, prompts or the order of stages. If something looks improvable, mention it at the end; do not act on it.

---

## 1. What the project is

A university project (Human Language Engineering course) on automated fact-checking of climate claims in social media posts. Given a post, the system decides whether it contains a checkable claim, retrieves evidence sentences from a Wikipedia-based corpus, labels each claim-sentence pair, and combines those labels into one verdict. The intended user is a human fact-checker who reviews the verdict together with its evidence. It is a research prototype, and its accuracy is modest (see section 5), so the UI must present results as assistance, not as truth.

The student will read, explain and present this code. **Readability matters more than cleverness.**

## 2. What already exists in the project folder

Read these before writing anything. The notebooks are the source of truth for behaviour: reuse their code, do not reinvent it.

```
climate-factcheck/
├── .venv/                          # existing virtual environment. Use it. Do not upgrade packages.
├── day1_baseline.ipynb             # data loading, split, Wikipedia corpus, BM25 baseline
├── day2_reranker.ipynb             # reranker fine-tuning and evaluation
├── day3_verdict.ipynb              # verdict model fine-tuning, LLM comparison
├── day4_end_to_end.ipynb           # full pipeline, aggregation, check_claim()   <- main reference
├── day5_social_media.ipynb         # detection, cleaning, check_post()           <- main reference
├── data/
│   ├── claims.parquet              # columns: claim_id, claim, claim_label, split
│   ├── pairs.parquet               # columns: claim_id, claim, evidence_id, article, evidence, label, entropy, split
│   ├── corpus.parquet              # columns: doc_id, title, text, labelled   (354,973 rows)
│   └── wiki_cache.json             # raw downloaded Wikipedia articles
├── models/
│   ├── reranker-ft/                # fine-tuned cross-encoder (sentence-transformers CrossEncoder)
│   └── verdict-ft/                 # fine-tuned NLI model + tokenizer (transformers)
└── results/                        # CSV / JSON / parquet outputs of the notebooks
    └── day4_config.json            # {"pool": 500, "k": 10, "tau": 0.8, ...}
```

**Do not delete, move or overwrite anything in `data/`, `models/` or `results/`.** New code goes in new files.

**The notebooks are the one exception: move all five into a new folder called `notebooks/`** (see step 0 in section 10). Move them, do not copy or rewrite them, and keep their saved outputs intact. They read files with relative paths such as `data/claims.parquet`, so after the move add one new first cell to each notebook, and change nothing else in them:

```python
import os
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")          # run from the project root so data/, models/ and results/ are found
```

Dataset: CLIMATE-FEVER (1,535 claims, 5 Wikipedia sentences each, labelled SUPPORTS / REFUTES / NOT_ENOUGH_INFO), split by claim into train / dev / test = 1,074 / 153 / 308. The corpus is the 5,240 labelled sentences plus distractor sentences from the same 1,344 Wikipedia articles.

## 3. Environment

- macOS, Apple Silicon (arm64), 24 GB RAM. PyTorch uses the `mps` device.
- Python 3.12, torch 2.16, datasets 5.2. Other versions: run `pip freeze` in the venv and work with what is installed.
- Local LLM through **Ollama**, model `qwen3:8b`. Ollama must be running for claim detection.

Things already learned the hard way. Respect them:

| Fact | Consequence |
| --- | --- |
| DeBERTa-v3 produced NaN losses when trained on MPS | The verdict model is RoBERTa-based. Do not switch model family. |
| The installed `transformers` rejects `warmup_ratio` in `TrainingArguments` | Use `warmup_steps` (an integer). The parameter is `eval_strategy`, not `evaluation_strategy`. |
| Some operations are unsupported on MPS | Set `os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"` before importing torch. |
| `bm25s` API in use | `bm25s.tokenize(texts, stopwords="en", stemmer=Stemmer.Stemmer("english"))`, `bm25s.BM25().index(tokens)`, `retriever.retrieve(query_tokens, k=k)` returns `(positions, scores)`. |
| Ollama Python client | `ollama.chat(model=..., think=False, format=<json schema>, options={"temperature": 0, "seed": 42}, messages=[...])`. `think=False` matters: with reasoning on, a call takes about 20 s instead of under 1 s. |

If an API call fails because of a version difference, read the installed package's signature and adapt. Do not upgrade or downgrade packages to make code fit.

## 4. The architecture to implement

Seven steps, in this order. Parameters are final.

| # | Stage | Method | Parameters |
| --- | --- | --- | --- |
| 1 | Claim detection | LLM `qwen3:8b`, zero-shot, JSON output `{"checkable": bool}` | temperature 0, no reasoning |
| 2 | Cleaning | Regular-expression rules, no model | see `rule_clean()` in day5 notebook |
| 3 | First-stage retrieval | BM25 over `title + ". " + text` | top **500** candidates |
| 4 | Reranking | Fine-tuned cross-encoder `models/reranker-ft` | keep top **10** |
| 5 | Verdict per pair | Fine-tuned NLI model `models/verdict-ft`; premise = evidence text, hypothesis = claim | returns label + confidence |
| 6 | Aggregation | Rule over the 10 pairs; a pair counts as SUPPORTS/REFUTES only if confidence ≥ **0.8** | four claim verdicts |
| 7 | Output | Verdict + evidence table + per-stage timings | |

Aggregation rule (exact):
- at least one SUPPORTS and at least one REFUTES → `DISPUTED`
- at least one SUPPORTS, no REFUTES → `SUPPORTS`
- at least one REFUTES, no SUPPORTS → `REFUTES`
- otherwise → `NOT_ENOUGH_INFO`

Label mapping for the verdict model: read `model.config.id2label` and map `entailment → SUPPORTS`, `contradiction → REFUTES`, `neutral → NOT_ENOUGH_INFO`. Never hard-code the index order.

Detection prompt (copy exactly from `DETECT_SYSTEM` and `DETECT_SCHEMA` in `day5_social_media.ipynb`).

**Deliberately NOT part of the architecture** (tested and rejected; do not add them): LLM normalisation of posts, LLM verdicts, a cascade to the LLM for uncertain pairs, LLM reasoning mode, a zero-shot NLI claim detector, dense retrieval.

## 5. Numbers the refactored code must reproduce

Evaluated on the 308 test claims, using the original clean claim text as input (no detection, no cleaning), pool 500, k 10, tau 0.8:

| Metric | Expected |
| --- | --- |
| Claim-level accuracy | 0.490 |
| Claim-level macro-F1 (4 labels) | 0.434 |
| Retrieval hit rate @10 (claims with evidence, n = 213) | 0.559 |
| Time per claim (retrieval + verdict) | about 0.7 s |

Differences of ±0.005 are acceptable (batching, floating point). If your numbers differ by more, **you have changed behaviour: find the cause; do not tune parameters to compensate.**

## 6. Target structure

One module per stage, so each part can be read and explained on its own. All components live in `src/`; all notebooks live in `notebooks/`.

```
climate-factcheck/
├── notebooks/             # the five day*.ipynb notebooks, moved here unchanged apart from the first cell
├── src/
│   ├── __init__.py
│   ├── config.py          # all paths and parameters in one place (POOL, TOP_K, TAU, model names, device)
│   ├── data.py            # load claims / pairs / corpus tables; build the corpus text list
│   ├── llm.py             # one small helper around ollama.chat with JSON-schema output
│   ├── detection.py       # stage 1: is_checkable(post) -> bool
│   ├── cleaning.py        # stage 2: rule_clean(post) -> str
│   ├── retrieval.py       # stage 3: build / save / load the BM25 index; search(query, k)
│   ├── reranking.py       # stage 4: load reranker; rerank(claim, candidate_positions) -> ordered positions
│   ├── verdict.py         # stage 5: load verdict model; predict(premises, claim) -> labels + confidences
│   ├── aggregation.py     # stage 6: aggregate(labels) and claim_verdict(pair_labels, confidences, tau)
│   └── pipeline.py        # stage 7: check_post(post, detect=True) -> Result; wires stages 1-6 together
├── scripts/
│   ├── build_index.py     # build the BM25 index once and save it to disk
│   ├── check.py           # command line: python scripts/check.py "some post text"
│   └── evaluate.py        # reproduce the section 5 numbers on the test split
├── app.py                 # Streamlit UI
├── tests/
│   └── test_pipeline.py   # fast tests for cleaning and aggregation (no models needed) + one smoke test
├── requirements.txt       # from pip freeze, trimmed to what the project imports
└── README.md
```

`src` is a package, and everything is run from the project root, so imports read `from src.pipeline import check_post`. Scripts and `app.py` must work when started from the project root (`python scripts/check.py "..."`, `streamlit run app.py`).

`pipeline.check_post` returns a small dataclass, for example:

```python
@dataclass
class Result:
    post: str                 # original text
    checkable: bool           # stage 1 outcome
    claim: str | None         # cleaned text used for retrieval and verdict
    verdict: str | None       # SUPPORTS / REFUTES / DISPUTED / NOT_ENOUGH_INFO, or None if not checkable
    evidence: list[dict]      # per sentence: rank, title, text, label, confidence, counted (bool)
    timings: dict[str, float] # seconds per stage
```

`counted` is True when the pair's confidence is ≥ tau and its label is SUPPORTS or REFUTES, so the UI can show which sentences actually decided the verdict.

## 7. Coding style

The student must be able to explain every line.

- Plain functions over classes. The only class is the `Result` dataclass.
- Each stage module exposes one or two public functions with clear names.
- Type hints on public functions.

**Where explanations go. Follow this exactly:**

1. **At the beginning of every script: one header docstring with the important information.** It says which pipeline stage the file implements, why that stage exists, the method and model it uses, the parameters it depends on (by their `config.py` names), and anything a reader must know before reading the code (for example, in `verdict.py`: that DeBERTa failed on the Apple GPU and a RoBERTa model is used, and that label order is read from the model's configuration). This header is the only place for background, design decisions and caveats.
2. **Inside each function: a short docstring that says what the function is used for**, with its inputs and what it returns. One to four lines. No history, no justification of design choices; those belong in the file header.
3. **Nothing else.** No inline comments scattered through the code, no comment blocks between functions, no commented-out code. If a line seems to need a comment to be understood, rewrite it with clearer names or move the explanation to the file header.

Example of the expected shape:

```python
"""
Stage 6: aggregation.

Combines the verdicts of the retrieved claim-sentence pairs into one verdict for the claim.
A single claim can have evidence on both sides, so there are four possible outcomes.
A pair only counts as evidence when the verdict model's confidence is at least TAU (config.py);
this cut-off was chosen on the development set because one false alarm among ten
sentences is enough to change the claim's verdict.
"""

def aggregate(labels: set[str]) -> str:
    """Return the claim verdict (SUPPORTS, REFUTES, DISPUTED or NOT_ENOUGH_INFO) for a set of pair labels."""
    ...
```
- Models are loaded once and reused (a module-level cached loader such as `functools.lru_cache` is fine). No global side effects at import time: importing a module must not load a model.
- No configuration frameworks, no dependency injection, no abstract base classes, no plugin systems, no async. If a simpler way exists, use it.
- All parameters live in `config.py`. No magic numbers elsewhere.
- Errors a user can cause get a clear message: Ollama not running, model `qwen3:8b` not pulled, model folders missing, BM25 index not built yet.

## 8. Performance detail: save the BM25 index

Building the BM25 index over 354,973 sentences takes noticeable time and must not happen on every start. `scripts/build_index.py` builds it once and saves it (bm25s can save and load an index; check the installed version for the exact call). `retrieval.py` loads the saved index and, if it is missing, tells the user to run the build script.

## 9. The UI (`app.py`, Streamlit)

Purpose: paste a social media post, press a button, see the verdict and why.

Layout:

1. **Title and one-line description.** Under it, a short notice: research prototype; verdicts are suggestions for a human reviewer; evidence comes from a fixed set of Wikipedia sentences on climate topics.
2. **Text area** for the post, with three example buttons that fill it: a true claim, a false claim, and an opinion with nothing to check.
3. **Options** (collapsed by default): a checkbox "Skip claim detection" (so the app works when Ollama is not running).
4. **"Check" button.**
5. **Results, shown stage by stage** so the user sees the pipeline working:
   - Detection: "Contains a checkable claim" or "Nothing to check"; if nothing to check, stop here and say so.
   - Cleaned claim text.
   - **Verdict**, large and colour-coded (supported: green, refuted: red, disputed: amber, not enough information: grey), with a one-sentence plain-language explanation of what that verdict means.
   - **Evidence table:** rank, article title, sentence, pair label, confidence. Visually mark the sentences that counted towards the verdict (confidence ≥ 0.8).
   - Timings per stage and total.
6. **"About" expander:** the seven stages with their methods, and the headline accuracy from section 5, stated plainly (about half of claims receive the correct verdict; wrong verdicts are mostly "not enough information", and the opposite verdict is rare, about 5%).

Technical requirements:
- Load models with `st.cache_resource` so they load once per session.
- Show a spinner while the pipeline runs.
- If Ollama is not reachable, show a clear message and suggest the "Skip claim detection" option. Do not crash.
- No accounts, no database, no logging of user input.
- Run with `streamlit run app.py`. Add `streamlit` to `requirements.txt`; installing it is the one permitted new dependency.

Keep `app.py` short. It should only call `pipeline.check_post` and render the `Result`; no pipeline logic in the UI file.

## 10. Order of work

Work in small steps and run each one before moving on. After each step, say briefly what you did and what you verified.

0. **Move the notebooks.** Create `notebooks/`, move the five `day*.ipynb` files into it, and add the working-directory cell from section 2 as the first cell of each. Confirm that every notebook still opens and still shows its saved outputs. Do not run the notebooks: several cells take an hour.
1. **Read** the day 4 and day 5 notebooks and `results/day4_config.json`. Summarise the pipeline back in a few lines and list anything in these instructions that conflicts with the notebooks. If there is a conflict, the notebooks win; tell the student.
2. `config.py`, `data.py`, `cleaning.py`, `aggregation.py` + their tests. These need no models, so the tests must pass immediately.
3. `retrieval.py` + `scripts/build_index.py`. Build and save the index; check that a search returns sensible sentences.
4. `reranking.py`, `verdict.py`.
5. `pipeline.py` with detection switched off + `scripts/evaluate.py`. **Reproduce the section 5 numbers.** Do not continue until they match.
6. `llm.py`, `detection.py`; enable detection in the pipeline. `scripts/check.py`.
7. `app.py`. Start it and try the three example posts.
8. `README.md`, `requirements.txt`.

## 11. README contents

- What the project does, in three sentences.
- The architecture table from section 4.
- Setup: activate the venv, install requirements, install Ollama and `ollama pull qwen3:8b`, run `scripts/build_index.py`.
- How to run: command line, UI, evaluation.
- What each module does (one line each).
- Results from section 5 and the main limitations: Wikipedia evidence only; benchmark claims are news-style, and performance drops on reworded posts (retrieval hit rate 0.559 → about 0.43 on synthetic social media posts); the verdict stage is the main source of error; English only.

## 12. What to ask before doing

- Anything that would delete or overwrite existing files. (Moving the notebooks into `notebooks/` and adding their first cell is already approved.)
- Installing any package other than `streamlit`.
- Retraining any model. The models in `models/` are final. Training scripts are **not** part of this task.
- Any change to parameters, prompts, models or the order of stages.

## 13. Finishing

When everything runs, give a short summary: the files created, the reproduced numbers next to the expected ones, how to launch the UI, and a list (not implemented) of improvements you noticed.