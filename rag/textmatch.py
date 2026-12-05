"""Deterministic text checks used by the grader and the verifier.

Small local models are better at copying a sentence than at making a yes/no judgement, so the
workflow asks them to quote and then checks the quote in code.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"%:?[a-z]|[a-z0-9_]+")
# API-like names in a question: dotted names (os.path.getmtime, datetime.utcnow()),
# snake_case names (dirs_exist_ok) and calls (scandir()).
_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+(?:\(\))?")
_SNAKE = re.compile(r"\b[A-Za-z]\w*_\w+\b")
_CALL = re.compile(r"(?<![\w.])[A-Za-z_]\w*\(\)")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def quote_in_text(quote: str, text: str, min_coverage: float = 0.75) -> bool:
    """True if the quote appears in the text (ignoring punctuation and spacing), or at least
    min_coverage of its words do. Quotes shorter than three words are rejected."""
    q = words(quote)
    if len(q) < 3:
        return False
    squash = lambda s: re.sub(r"[^0-9a-z%]+", "", s.lower())  # noqa: E731
    if squash(quote) in squash(text):
        return True
    present = set(words(text))
    return sum(w in present for w in q) / len(q) >= min_coverage


def api_terms(question: str) -> list[str]:
    """API-like names the question explicitly asks about (lower-cased, without '()')."""
    found = []
    for m in _DOTTED.findall(question) + _SNAKE.findall(question) + _CALL.findall(question):
        t = m.lower().removesuffix("()")
        if t in ("e.g", "i.e") or t in found:
            continue
        found.append(t)
    return found


def term_present(term: str, text: str) -> bool:
    """A dotted name counts as present if any suffix of two or more components appears
    (so pathlib.Path.mkdir matches text that says Path.mkdir)."""
    text = text.lower()
    parts = term.split(".")
    if len(parts) == 1:
        return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None
    for i in range(0, len(parts) - 1):
        suffix = ".".join(parts[i:])
        if re.search(rf"(?<!\w){re.escape(suffix)}(?!\w)", text):
            return True
    return False


def missing_terms(question: str, texts: list[str]) -> list[str]:
    joined = "\n".join(texts)
    return [t for t in api_terms(question) if not term_present(t, joined)]
