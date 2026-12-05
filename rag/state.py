"""Typed state of the LangGraph workflow.

Passage texts are deliberately NOT stored in state: nodes keep chunk ids and look the text up
in the store. That keeps the state small, makes it cheap to log, and means every id in state
can be checked against the index (a citation to an id that was never retained is detectable).
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class RAGState(TypedDict, total=False):
    # input
    question: str                 # the user's question, never modified
    # retrieval loop
    query: str                    # current search query (rewritten on a corrective retry)
    top_k: int                    # passages to retrieve (widened on a retry)
    retries: int                  # corrective retrieval loops taken so far (bounded)
    retrieved: list[str]          # chunk ids from the latest retrieval, rank order
    # sufficiency decision (explicit, routed on)
    missing_terms: list[str]      # API names in the question that no retrieved passage mentions
    evidence: list[dict]          # [{chunk_id, quote}] quotes the grader copied AND code found in the passage
    retained: list[str]           # ids of passages with verified evidence
    sufficient: bool | None       # no missing API names and at least one verified evidence quote
    sufficiency_reason: str       # grader's one-line reason, reused by the rewrite step
    # generation and verification loop
    answer: str
    citations: list[dict]         # [{doc, location, chunk_id}] for every cited retained passage
    generator_declined: bool      # generator said the passages do not contain the answer
    generation_attempts: int      # bounded by workflow.max_generation_attempts
    verified: bool | None         # verification result; None if verification was never reached
    verification_notes: str       # unsupported claims, fed back into a regeneration
    # outcome
    refused: bool
    termination: str              # answered | refused_no_context | refused_unverified |
                                  # answered_unverified | retry_limit | error
    trace: Annotated[list[dict], operator.add]  # node visits with timings (appended)
