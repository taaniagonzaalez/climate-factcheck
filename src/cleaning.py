"""
Stage 2: cleaning.

Removes the parts of a social media post that carry no factual content and would only
add noise to the search: links, @mentions, the "#" of hashtags and emoji.
Method: five regular-expression rules, applied in order. No model, so it costs no time.

1. Remove links (http://... and https://...).
2. Remove @mentions.
3. Keep the word of a hashtag and split it where a lowercase letter meets a capital one:
   "#SeaLevelRise" becomes "Sea Level Rise".
4. Replace every character that is not a letter, a digit, a space or common punctuation
   with a space. This is what removes emoji.
5. Collapse repeated spaces and trim the ends.

What it cannot do: fix informal wording, typos or missing context. Rewriting the post with
the LLM was tested for that (day 5 notebook) and rejected: it was not clearly better than
these rules and added about 1.5 seconds per post.
"""

import re


def rule_clean(post: str) -> str:
    """Return the post without links, mentions, hashtag signs and emoji, with tidy spaces."""
    text = re.sub(r"https?://\S+", " ", post)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", lambda m: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1)), text)
    text = re.sub(r"[^\w\s.,;:!?%°'\"()\-/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
