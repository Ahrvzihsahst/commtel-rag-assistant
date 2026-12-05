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
    "You find the sentences in documentation passages that answer a developer's question. "
    "Copy sentences exactly as written. Never use your own knowledge. Reply with JSON only."
)

GRADE_PROMPT = """Question: {question}

Passages:
{passages}

Copy every sentence (or table row) from the passages that directly answers the question.
Return JSON:
{{"evidence": [{{"passage": "P1", "quote": "exact sentence copied from P1"}}], "answerable": true or false}}

Rules:
- Copy the text exactly; do not paraphrase.
- Only include sentences that answer the question, not sentences that merely mention the same topic.
- If no passage answers the question, return {{"evidence": [], "answerable": false}}.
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

Sentences the grader found that answer the question:
{evidence}
{feedback}
Answer in 1 to 3 short sentences using only these passages. Do not add negations, advice or conclusions the passages do not state. End each sentence with its passage label, like [P1]."""

REGENERATE_FEEDBACK = """
Your previous answer was rejected by the checker: {notes}
Write a new answer that states only what the passages say.
"""

VERIFY_SYSTEM = (
    "You are a strict fact checker. For each claim in an answer you copy the sentence from the cited "
    "passages that supports it. Never use your own knowledge. Reply with JSON only."
)

VERIFY_PROMPT = """Question: {question}

Answer to check:
{answer}

Cited passages:
{passages}

Split the answer into its factual claims. For each claim, copy the exact passage sentence that states it, or null if no passage states it (also null if the passage says something different or the opposite).
Return JSON: {{"claims": [{{"claim": "...", "support": "exact sentence or null"}}]}}"""
