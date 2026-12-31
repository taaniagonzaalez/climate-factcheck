"""
Web interface (Streamlit) for the climate fact-checking pipeline.

Paste a social media post, press "Check", and see what every stage of the pipeline did:
detection, cleaned claim, verdict, evidence sentences and timings. This file only draws
the page. All the work is done by pipeline.check_post, and the page renders the Result it
returns; there is no pipeline logic here.

The intended user is a human fact-checker. The system is a research prototype that gives
the correct verdict for about half of the benchmark claims, so the page presents every
verdict as a suggestion and always shows the evidence behind it.

How Streamlit works, in one paragraph: the whole file runs again from top to bottom every
time the user clicks something. Values that must survive a rerun live in st.session_state
(here: the text of the post). Slow objects that must be created only once are wrapped in
st.cache_resource (here: the corpus, the BM25 index and the two models).

The three example posts were chosen because the pipeline handles them well; they are a
demonstration, not a measure of accuracy. Nothing the user types is saved or logged.

Run from the project root with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from src import config, pipeline

EXAMPLES = {
    "Example: a true claim": "Arctic sea ice has been shrinking for decades 🧊 #ClimateChange",
    "Example: a false claim": "lol sea levels have not risen in the last hundred years, stop the panic #ClimateHoax",
    "Example: an opinion": "Honestly I'm so tired of hearing about recycling every single day 🙄",
}

VERDICT_TITLES = {
    config.SUPPORTS: "Supported",
    config.REFUTES: "Refuted",
    config.DISPUTED: "Disputed",
    config.NOT_ENOUGH_INFO: "Not enough information",
}

VERDICT_COLOURS = {
    config.SUPPORTS: "#2e7d32",
    config.REFUTES: "#c62828",
    config.DISPUTED: "#a65f00",
    config.NOT_ENOUGH_INFO: "#616161",
}

VERDICT_EXPLANATIONS = {
    config.SUPPORTS: "At least one retrieved Wikipedia sentence supports the claim with high confidence, "
                     "and none contradicts it.",
    config.REFUTES: "At least one retrieved Wikipedia sentence contradicts the claim with high confidence, "
                    "and none supports it.",
    config.DISPUTED: "Some retrieved Wikipedia sentences support the claim and others contradict it, "
                     "so both sides need to be read.",
    config.NOT_ENOUGH_INFO: "None of the retrieved Wikipedia sentences supports or contradicts the claim with "
                            "enough confidence. This does not mean the claim is false.",
}

COUNTED_ROW_COLOURS = {config.SUPPORTS: "#d7efd9", config.REFUTES: "#f8d7d7"}

ABOUT_TEXT = f"""
**The seven stages**

| # | Stage | Method |
| --- | --- | --- |
| 1 | Claim detection | Local LLM `{config.LLM_MODEL}`, asked whether the post contains a checkable claim |
| 2 | Cleaning | Rules that remove links, mentions, hashtag signs and emoji |
| 3 | First-stage retrieval | BM25 word matching over 354,973 Wikipedia sentences, top {config.POOL} |
| 4 | Reranking | Fine-tuned cross-encoder, keeps the best {config.TOP_K} |
| 5 | Verdict per sentence | Fine-tuned RoBERTa NLI model: supports, refutes or not enough information |
| 6 | Aggregation | One verdict from the {config.TOP_K} sentences; a sentence counts only at confidence {config.TAU} or more |
| 7 | Output | Verdict, evidence table and time per stage |

**How accurate is it?**

On the 308 test claims of the CLIMATE-FEVER benchmark, about half of the claims receive the
correct verdict (accuracy 0.49, macro-F1 0.43). When the verdict is wrong it is mostly
"not enough information" or an over-reading of weak evidence. The opposite verdict
(a supported claim called refuted, or the reverse) is rare, about 5% of those claims.

**Limits**

Evidence comes only from a fixed set of Wikipedia sentences on climate topics. The system
reads English only, and it was measured on news-style claims: on posts written the way
people write on social media it finds the right evidence less often.
"""


@st.cache_resource(show_spinner="Loading the models (only the first time)...")
def load_models() -> bool:
    """Load the corpus, the index and the models once for the whole session."""
    pipeline.load_models()
    return True


def use_example(text: str) -> None:
    """Put an example post into the text area."""
    st.session_state["post"] = text


def show_verdict(verdict: str) -> None:
    """Draw the verdict as a large coloured box with a plain-language explanation under it."""
    st.markdown(
        f'<div style="background-color:{VERDICT_COLOURS[verdict]}; color:white; padding:0.8rem 1.2rem; '
        f'border-radius:0.5rem; font-size:1.8rem; font-weight:600;">{VERDICT_TITLES[verdict]}</div>',
        unsafe_allow_html=True,
    )
    st.write(VERDICT_EXPLANATIONS[verdict])
    st.caption("This is a suggestion for a human reviewer, not a statement of truth. Read the evidence below.")


def colour_counted_row(row: pd.Series) -> list[str]:
    """Return the cell styles of one evidence row: coloured when the sentence counted towards the verdict."""
    if row["Counted"] != "yes":
        return [""] * len(row)
    return [f"background-color: {COUNTED_ROW_COLOURS[row['Label']]}; color: black"] * len(row)


def show_evidence(evidence: list[dict]) -> None:
    """Draw the evidence table, with the sentences that counted towards the verdict highlighted."""
    table = pd.DataFrame({
        "Rank": [row["rank"] for row in evidence],
        "Article": [row["title"] for row in evidence],
        "Sentence": [row["text"] for row in evidence],
        "Label": [row["label"] for row in evidence],
        "Confidence": [row["confidence"] for row in evidence],
        "Counted": ["yes" if row["counted"] else "" for row in evidence],
    }).set_index("Rank")
    st.table(table.style.apply(colour_counted_row, axis=1).format({"Confidence": "{:.2f}"}))
    st.caption(f"Highlighted rows counted towards the verdict: the label is SUPPORTS or REFUTES "
               f"and the confidence is at least {config.TAU}.")


def show_timings(timings: dict[str, float]) -> None:
    """Draw the time each stage took and the total, in seconds."""
    seconds = {stage: f"{value:.2f} s" for stage, value in timings.items()}
    seconds["total"] = f"{sum(timings.values()):.2f} s"
    st.table(pd.DataFrame([seconds], index=["time"]))


def show_result(result: pipeline.Result) -> None:
    """Draw a Result stage by stage, stopping after detection when there is nothing to check."""
    st.subheader("1. Claim detection")
    if "detection" not in result.timings:
        st.write("Skipped. The post is treated as if it contained a checkable claim.")
    elif result.checkable:
        st.write("Contains a checkable claim.")

    if not result.checkable:
        st.warning("Nothing to check. No factual climate claim was found in this post, so the pipeline stopped here.")
        show_timings(result.timings)
        return

    st.subheader("2. Cleaned claim")
    st.write(result.claim)

    st.subheader("3. Verdict")
    show_verdict(result.verdict)

    st.subheader("4. Evidence")
    show_evidence(result.evidence)

    st.subheader("5. Time per stage")
    show_timings(result.timings)


def run_check(post: str, skip_detection: bool) -> None:
    """Run the pipeline on the post and draw the result, or a clear message if something is missing."""
    try:
        load_models()
        with st.spinner("Checking the post..."):
            result = pipeline.check_post(post, detect=not skip_detection)
    except ConnectionError as error:
        st.error(f'{error} You can also open "Options" and tick "Skip claim detection".')
        return
    except (FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
        return
    show_result(result)


def main() -> None:
    """Draw the page: introduction, input, options, the Check button, results and the About section."""
    st.set_page_config(page_title="Climate claim checker")
    st.title("Climate claim checker")
    st.write("Paste a social media post about climate. The system looks for evidence in Wikipedia "
             "and suggests a verdict, showing each step.")
    st.info("Research prototype. Verdicts are suggestions for a human reviewer, not statements of truth. "
            "Evidence comes from a fixed set of Wikipedia sentences on climate topics.")

    st.session_state.setdefault("post", "")
    post = st.text_area("Post", key="post", height=110, placeholder="Paste or write a post here")
    for column, (name, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(name, on_click=use_example, args=(text,), width="stretch")

    with st.expander("Options"):
        skip_detection = st.checkbox("Skip claim detection",
                                     help="Use this when Ollama is not running. Every post is then treated as a claim.")

    if st.button("Check", type="primary"):
        if post.strip():
            run_check(post, skip_detection)
        else:
            st.warning("Write or paste a post first.")

    with st.expander("About"):
        st.markdown(ABOUT_TEXT)


main()
