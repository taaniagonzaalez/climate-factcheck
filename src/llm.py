"""
Helper for the local LLM (used by stage 1, claim detection).

One function that sends a system message and a user message to the model LLM_MODEL
(config.py) through Ollama, which runs the model on this computer, and returns the answer
as a Python dictionary.

Three settings make the answer usable by a program:
- format=schema: the model must answer with JSON that follows the given JSON schema, so
  the answer can be read without guessing.
- temperature LLM_TEMPERATURE (0) and seed LLM_SEED: the same input gives the same answer.
- think=False: reasoning mode is switched off. With it on, a call takes about 20 seconds
  instead of under one, and it was not needed for this task.

Ollama must be running and the model must have been downloaded once with
"ollama pull". Both problems are reported with a message that says what to do.
"""

import json

import ollama

from src import config


def ask_json(system: str, user: str, schema: dict) -> dict:
    """Send one system and one user message to the LLM and return its JSON answer as a dictionary."""
    try:
        reply = ollama.chat(
            model=config.LLM_MODEL,
            think=False,
            format=schema,
            options={"temperature": config.LLM_TEMPERATURE, "seed": config.LLM_SEED},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
    except ConnectionError:
        raise ConnectionError(
            "Ollama is not running, and claim detection needs it. "
            "Start the Ollama application (or run: ollama serve) and try again."
        ) from None
    except ollama.ResponseError as error:
        if error.status_code == 404:
            raise RuntimeError(
                f"The model {config.LLM_MODEL} is not installed in Ollama. "
                f"Download it once with:  ollama pull {config.LLM_MODEL}"
            ) from None
        raise
    return json.loads(reply["message"]["content"])
