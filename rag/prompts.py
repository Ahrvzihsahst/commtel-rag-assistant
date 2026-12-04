"""Prompts for the four LLM calls. Passages are labelled P1..Pn inside a prompt; the labels
are mapped back to chunk ids in code, so the model never has to copy long ids."""
from __future__ import annotations

from .chunking import Chunk

NOT_COVERED = "NOT_COVERED"


def format_passages(chunks: list[Chunk], max_chars: int = 1400) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        text = c.text if len(c.text) <= max_chars else c.text[:max_chars] + " ..."
        blocks.append(f"[P{i}] (doc: {c.doc}; section: {c.section_title}; anchor: {c.anchor})\n{text}")
    return "\n\n".join(blocks)


GRADE_SYSTEM = (
    "You check whether documentation passages contain the answer to a developer's question. "
    "Judge only from the passages, never from your own knowledge. Reply with JSON only."
)

GRADE_PROMPT = """Question: {question}

Passages:
{passages}

Return JSON with exactly these keys:
{{"relevant": ["P1", ...], "sufficient": true or false, "reason": "one short sentence"}}

Rules:
- "relevant": labels of passages that contain information needed to answer the question.
- "sufficient": true only if the relevant passages together state the specific answer. A passage that only mentions the same function or topic without answering is not enough.
- If the question asks about a module, function or option that none of the passages describe, "sufficient" is false.
"""

REWRITE_SYSTEM = "You turn developer questions into short keyword search queries for Python documentation."

REWRITE_PROMPT = """Question: {question}
Previous search query: {query}
Why the previous results were not enough: {reason}

Write one new search query (at most 12 words) using the exact module, class, function, parameter or format-code names a documentation page would use. Output only the query."""

GENERATE_SYSTEM = (
    "You answer questions about Python using ONLY the documentation passages provided. "
    "Do not use outside knowledge. Every sentence must end with the label of the passage it comes from, "
    f"like [P2]. If the passages do not contain the answer, reply with exactly {NOT_COVERED}."
)

GENERATE_PROMPT = """Question: {question}

Passages:
{passages}
{feedback}
Answer in 1 to 4 short sentences, citing passages as [P1], [P2], ... after each sentence."""

REGENERATE_FEEDBACK = """
Your previous answer was rejected by the checker: {notes}
Write a new answer that states only what the passages say.
"""

VERIFY_SYSTEM = (
    "You are a strict fact checker. You check an answer against the passages it cites and nothing else. "
    "Reply with JSON only."
)

VERIFY_PROMPT = """Question: {question}

Answer to check:
{answer}

Cited passages:
{passages}

Is every factual claim in the answer directly supported by the cited passages?
Return JSON: {{"supported": true or false, "unsupported_claims": ["..."]}}"""
