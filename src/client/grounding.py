"""
Application-level safeguard against made-up answers (Part C / Part D).

The LLM is told to cite the source file after every fact, e.g. [faq.txt], and
to say NOT_SPECIFIED when the documents are silent. Python then checks the
answer, because a small model cannot be trusted to follow rules by itself.
"""

import re

NOT_SPECIFIED = "The available documents do not specify this."

CITATION = re.compile(r"\[([A-Za-z0-9_]+\.txt)\]")
SOURCE_LINE = re.compile(r"source:\s*([A-Za-z0-9_]+\.txt)")


def sources_in(observations: str) -> set[str]:
    """File names that appear in tool results ("source: faq.txt ...")."""
    return set(SOURCE_LINE.findall(observations))


def check_grounding(answer: str, observations: str) -> list[str]:
    """
    Return a list of warnings (empty = the answer passed the checks).

    1. every [file.txt] the answer cites must really have been retrieved
    2. an answer must cite at least one source, unless it says NOT_SPECIFIED
    """
    warnings = []
    retrieved = sources_in(observations) | set(CITATION.findall(observations))
    cited = set(CITATION.findall(answer))

    for name in sorted(cited - retrieved):
        warnings.append(f"cites {name}, which was never retrieved")
    if not cited and NOT_SPECIFIED.lower() not in answer.lower():
        warnings.append("no source cited for the claims in the answer")
    return warnings
