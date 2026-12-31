"""
Stage 5: verdict per claim-sentence pair.

Decides what one evidence sentence says about the claim: SUPPORTS, REFUTES or
NOT_ENOUGH_INFO. This is a natural language inference (NLI) task: the evidence sentence is
the premise and the claim is the hypothesis. The order matters and is fixed: premise
first, claim second.

Model: a RoBERTa NLI model fine-tuned on the training pairs in the day 3 notebook and
stored in VERDICT_DIR (config.py). DeBERTa-v3 was tried first and produced NaN losses when
trained on the Apple GPU, so the model family is RoBERTa and must stay RoBERTa.

The model answers with the NLI names entailment / contradiction / neutral. Which output
position belongs to which name is read from the model's own configuration
(model.config.id2label) and never written by hand, because the order differs between models.

For each pair the function returns the label with the highest probability and that
probability, called the confidence. Stage 6 uses the confidence to ignore unsure pairs.
Inputs longer than VERDICT_MAX_LENGTH tokens are cut; pairs are processed in batches of
VERDICT_BATCH_SIZE on DEVICE. The model is loaded once and reused (functools.lru_cache).
"""

from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config

NLI_TO_VERDICT = {
    "entailment": config.SUPPORTS,
    "contradiction": config.REFUTES,
    "neutral": config.NOT_ENOUGH_INFO,
}


@lru_cache(maxsize=1)
def load_verdict_model() -> tuple:
    """Return (tokenizer, model, labels), where labels[i] is the verdict for output position i."""
    if not config.VERDICT_DIR.exists():
        raise FileNotFoundError(
            f"The verdict model was not found in {config.VERDICT_DIR}. "
            "It is created by notebooks/day3_verdict.ipynb."
        )
    tokenizer = AutoTokenizer.from_pretrained(config.VERDICT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(config.VERDICT_DIR).to(config.DEVICE).eval()
    labels = [NLI_TO_VERDICT[model.config.id2label[i].lower()] for i in range(model.config.num_labels)]
    return tokenizer, model, labels


def predict(premises: list[str], claim: str) -> tuple[list[str], list[float]]:
    """Return one label and one confidence (0 to 1) for each evidence sentence paired with the claim."""
    tokenizer, model, labels = load_verdict_model()
    pair_labels, confidences = [], []
    for start in range(0, len(premises), config.VERDICT_BATCH_SIZE):
        batch = premises[start:start + config.VERDICT_BATCH_SIZE]
        encoded = tokenizer(batch, [claim] * len(batch), truncation=True, max_length=config.VERDICT_MAX_LENGTH,
                            padding=True, return_tensors="pt").to(config.DEVICE)
        with torch.no_grad():
            logits = model(**encoded).logits
        probabilities = torch.softmax(logits.float(), dim=-1).cpu()
        best = probabilities.argmax(dim=-1)
        pair_labels += [labels[i] for i in best.tolist()]
        confidences += probabilities.max(dim=-1).values.tolist()
    return pair_labels, confidences
