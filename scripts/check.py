"""
Command line: check one social media post.

Runs the whole pipeline (pipeline.check_post) on the text given as argument and prints
what each stage did: the detection outcome, the cleaned claim, the verdict, the evidence
sentences with their labels and confidences, and the time per stage. Sentences marked
with "*" counted towards the verdict (label SUPPORTS or REFUTES, confidence at least TAU).

Run from the project root with:
    python scripts/check.py "some post text"
    python scripts/check.py --skip-detection "some post text"      (when Ollama is not running)

The verdict is a suggestion for a human reviewer, not a statement of truth: on the
benchmark about half of the claims receive the correct verdict.

The first lines put the project root on Python's search path so that "from src import ..."
works when this file is started directly.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.pipeline import Result, check_post


def print_result(result: Result) -> None:
    """Print a Result stage by stage in plain text."""
    print("POST:", result.post)
    if not result.checkable:
        print("DETECTION: nothing to check. Stopped here.")
    else:
        print("CLEANED CLAIM:", result.claim)
        print("VERDICT:", result.verdict)
        print(f"\nEVIDENCE (* = counted towards the verdict, confidence >= {config.TAU})")
        for row in result.evidence:
            mark = "*" if row["counted"] else " "
            print(f"{mark} {row['rank']:>2}  {row['label']:<15}  {row['confidence']:.3f}  {row['title']}. {row['text']}")
    times = " | ".join(f"{stage} {seconds:.2f} s" for stage, seconds in result.timings.items())
    print(f"\nTIME: {times} | total {sum(result.timings.values()):.2f} s")


def main() -> None:
    """Read the post from the command line, run the pipeline and print the result."""
    parser = argparse.ArgumentParser(description="Check a social media post about climate against Wikipedia evidence.")
    parser.add_argument("post", help="the text of the post, in quotes")
    parser.add_argument("--skip-detection", action="store_true", help="skip stage 1 (use when Ollama is not running)")
    arguments = parser.parse_args()

    try:
        result = check_post(arguments.post, detect=not arguments.skip_detection)
    except ConnectionError as error:
        sys.exit(f"{error}\nOr skip claim detection:  python scripts/check.py --skip-detection \"...\"")
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(str(error))
    print_result(result)


if __name__ == "__main__":
    main()
