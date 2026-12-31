"""
Stage 1: claim detection.

Decides whether a post contains anything to check. Most social media posts are opinions,
questions, jokes or calls to action; sending them through retrieval and verdict would
waste time and produce a verdict for something that makes no claim.

Method: the local LLM (llm.py, model LLM_MODEL in config.py) is asked directly, zero-shot:
it gets written guidelines (DETECT_SYSTEM) and no examples, and must answer with the JSON
object {"checkable": true or false} (DETECT_SCHEMA). On the day 5 test posts it let through
93.5% of the posts with a claim and stopped 98 of 100 posts without one, in about half a
second per post. A smaller model without an LLM was also tested and dropped too many real
claims.

Caveat: the test posts were written by the same LLM, which flatters this result.
The prompt and the schema are copied from the day 5 notebook and must not be reworded:
the measured results belong to this exact text.
"""

from src import llm

DETECT_SYSTEM = """You screen social media posts for a fact-checking system.
Answer whether the post contains a factual claim about climate or the environment that could be checked against scientific evidence.
Opinions, feelings, questions, jokes and calls to action without a factual statement are NOT checkable."""

DETECT_SCHEMA = {"type": "object", "properties": {"checkable": {"type": "boolean"}}, "required": ["checkable"]}


def is_checkable(post: str) -> bool:
    """Return True when the LLM finds a factual climate claim in the post that could be checked."""
    answer = llm.ask_json(DETECT_SYSTEM, f"POST: {post}", DETECT_SCHEMA)
    return bool(answer["checkable"])
