"""LangGraph workflow: retrieve -> grade sufficiency -> (rewrite & retry | refuse | generate)
-> verify -> (finalize | regenerate | finalize_unverified).

Termination is guaranteed by construction:
* the only cycles are rewrite->retrieve->grade (bounded by ``retries < max_retries``) and
  verify->generate (bounded by ``generation_attempts < max_generation_attempts``);
* every router has a terminal branch once its counter is exhausted;
* ``recursion_limit`` is passed on every invoke as a backstop, and ``run_query`` converts any
  exception into a defined outcome, so no request can exit without a termination reason.
"""
from __future__ import annotations

import re
import time
from functools import wraps
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from . import prompts
from .chunking import Chunk
from .config import AppConfig
from .llm import LLMClient, LLMUnavailable, parse_json
from .retrieval import Retriever
from .state import RAGState
from .store import VectorStore
from .textmatch import missing_terms, quote_in_text, words

_LABEL_GROUP = re.compile(r"\[\s*(P\d+(?:\s*[,;]\s*P\d+)*)\s*\]")


def _timed(name: str, fn: Callable[[RAGState], dict]) -> Callable[[RAGState], dict]:
    @wraps(fn)
    def wrapper(state: RAGState) -> dict:
        t0 = time.perf_counter()
        update = fn(state)
        update = dict(update)
        update["trace"] = [{"node": name, "ms": round((time.perf_counter() - t0) * 1000, 1)}]
        return update
    return wrapper


class Workflow:
    def __init__(self, cfg: AppConfig, store: VectorStore, retriever: Retriever, llm: LLMClient) -> None:
        self.cfg = cfg
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.wf = cfg.workflow
        self.tokens = cfg.llm.max_tokens

    # ---------------------------------------------------------------- nodes
    def retrieve(self, state: RAGState) -> dict:
        queries = [state["query"]]
        if state.get("retries", 0) > 0 and state["query"] != state["question"]:
            queries.append(state["question"])  # on a retry, fuse rewritten and original query
        return {"retrieved": self.retriever.search(queries, k=state["top_k"])}

    def grade(self, state: RAGState) -> dict:
        """Sufficiency = (1) every API name the question asks about appears in a retrieved
        passage (deterministic, no LLM) and (2) the LLM copies at least one sentence that answers
        the question and that sentence is found in the passage it names (checked in code)."""
        chunks = self.store.get_many(state.get("retrieved", []))
        if not chunks:
            return {"retained": [], "evidence": [], "missing_terms": [], "sufficient": False,
                    "sufficiency_reason": "retrieval returned no passages"}
        missing = missing_terms(state["question"], [c.embedding_text() for c in chunks])
        if missing:
            return {"retained": [], "evidence": [], "missing_terms": missing, "sufficient": False,
                    "sufficiency_reason": "no retrieved passage mentions " + ", ".join(missing)}
        raw = self.llm.complete(
            prompts.GRADE_SYSTEM,
            prompts.GRADE_PROMPT.format(question=state["question"],
                                        passages=prompts.format_passages(chunks)),
            max_tokens=self.tokens.grade, json_mode=True)
        verdict = parse_json(raw)
        items = verdict.get("evidence") if isinstance(verdict.get("evidence"), list) else []
        evidence: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            m = re.search(r"\d+", str(item.get("passage", "")))
            quote = str(item.get("quote") or "").strip()
            candidates = ([chunks[int(m.group()) - 1]] if m and 1 <= int(m.group()) <= len(chunks) else []) + chunks
            for c in candidates:  # accept the quote if it is found in the named passage (or any other)
                if quote_in_text(quote, c.text):
                    evidence.append({"chunk_id": c.chunk_id, "quote": quote[:400]})
                    break
        order = {c.chunk_id: i for i, c in enumerate(chunks)}
        retained = sorted({e["chunk_id"] for e in evidence}, key=order.get)
        sufficient = bool(evidence)
        if sufficient:
            reason = f"{len(evidence)} answering sentence(s) found in {len(retained)} passage(s)"
        elif items:
            reason = "the sentences the grader quoted were not found in the passages"
        else:
            reason = "no passage contains a sentence that answers the question"
        return {"retained": retained, "evidence": evidence, "missing_terms": [],
                "sufficient": sufficient, "sufficiency_reason": reason}

    def rewrite(self, state: RAGState) -> dict:
        raw = self.llm.complete(
            prompts.REWRITE_SYSTEM,
            prompts.REWRITE_PROMPT.format(question=state["question"], query=state["query"],
                                          reason=state.get("sufficiency_reason") or "not stated"),
            max_tokens=self.tokens.rewrite)
        new_query = raw.strip().strip('"').splitlines()[0][:300] if raw.strip() else ""
        if not new_query or new_query.lower() == state["query"].lower():
            new_query = f"{state['question']} {state.get('sufficiency_reason', '')}".strip()
        return {"query": new_query, "retries": state.get("retries", 0) + 1,
                "top_k": self.cfg.retrieval.top_k_retry}

    def generate(self, state: RAGState) -> dict:
        chunks = self.store.get_many(state["retained"])
        notes = state.get("verification_notes") or ""
        feedback = prompts.REGENERATE_FEEDBACK.format(notes=notes) if notes else ""
        raw = self.llm.complete(
            prompts.GENERATE_SYSTEM,
            prompts.GENERATE_PROMPT.format(question=state["question"],
                                           passages=prompts.format_passages(chunks),
                                           evidence=self._format_evidence(state.get("evidence", []), chunks),
                                           feedback=feedback),
            max_tokens=self.tokens.generate)
        attempts = state.get("generation_attempts", 0) + 1
        if not raw.strip() or prompts.NOT_COVERED in raw.upper().replace(" ", "_"):
            return {"generator_declined": True, "generation_attempts": attempts,
                    "answer": "", "citations": []}
        answer, citations = self._resolve_citations(raw.strip(), chunks)
        return {"answer": answer, "citations": citations, "generator_declined": False,
                "generation_attempts": attempts}

    def verify(self, state: RAGState) -> dict:
        citations = state.get("citations") or []
        if not citations:
            return {"verified": False, "verification_notes": "the answer cites no retained passage"}
        if any(c.get("chunk_id") not in state["retained"] for c in citations):
            return {"verified": False, "verification_notes": "the answer cites a passage that was not retained"}
        cited = self.store.get_many([c["chunk_id"] for c in citations])
        raw = self.llm.complete(
            prompts.VERIFY_SYSTEM,
            prompts.VERIFY_PROMPT.format(question=state["question"], answer=state["answer"],
                                         passages=prompts.format_passages(cited)),
            max_tokens=self.tokens.verify, json_mode=True)
        claims = parse_json(raw).get("claims")
        texts = [c.text for c in cited]
        answer_text = _strip_citations(state["answer"])
        checked, unsupported = 0, []
        for cl in claims if isinstance(claims, list) else []:
            if not isinstance(cl, dict):
                continue
            claim = _strip_citations(str(cl.get("claim") or ""))
            if len(words(claim)) < 3:  # "...", a bare citation tag or a label is not a claim
                continue
            checked += 1
            support = str(cl.get("support") or "")
            ok = (support.lower() not in ("", "null", "none")
                  and any(quote_in_text(support, t, 0.7) for t in texts))
            # a claim copied (nearly) verbatim from a cited passage is supported by construction
            ok = ok or any(quote_in_text(claim, t, 0.8) for t in texts)
            if not ok:
                unsupported.append(claim[:150])
        if checked == 0:  # checker gave nothing usable: fall back to checking the answer itself
            if any(quote_in_text(answer_text, t, 0.8) for t in texts):
                return {"verified": True, "verification_notes": "answer text found in cited passage"}
            return {"verified": False, "verification_notes": "checker returned no checkable claims"}
        if unsupported:
            return {"verified": False, "verification_notes": "no supporting sentence for: " + "; ".join(unsupported)}
        return {"verified": True, "verification_notes": ""}

    def refuse(self, state: RAGState) -> dict:
        docs = ", ".join(d["doc"] for d in self.store.documents()) or "the indexed documentation"
        if state.get("generator_declined"):
            why = "the retained passages did not contain the answer"
        else:
            why = (state.get("sufficiency_reason") or "no passage answered the question").rstrip(". ")
        answer = (f"The documentation I hold ({docs}) does not cover this. "
                  f"I searched for \"{state['query']}\""
                  + (f" after {state.get('retries', 0)} reformulation(s)" if state.get("retries") else "")
                  + f", but {why[:1].lower() + why[1:]}.")
        return {"answer": answer, "refused": True, "citations": [],
                "termination": "refused_no_context"}

    def finalize(self, state: RAGState) -> dict:
        answer = re.sub(r"^\s*\[[^\]]*#[^\]]*\]\s*", "", state["answer"])  # drop a citation placed before the text
        return {"refused": False, "termination": "answered", "answer": answer}

    def finalize_unverified(self, state: RAGState) -> dict:
        notes = state.get("verification_notes") or "unsupported content"
        if self.wf.on_verify_fail == "disclose":
            return {"refused": False, "termination": "answered_unverified",
                    "answer": f"{state['answer']}\n\n[Warning: this answer failed verification "
                              f"against its sources: {notes}]"}
        return {"refused": True, "termination": "refused_unverified", "citations": [],
                "answer": ("I found related documentation but could not produce an answer that is "
                           f"supported by it, so I am not answering. Checker notes: {notes}")}

    # -------------------------------------------------------------- routers
    def route_after_grade(self, state: RAGState) -> str:
        if state.get("sufficient"):
            return "generate"
        if state.get("retries", 0) < self.wf.max_retries:
            return "rewrite"
        return "refuse"

    def route_after_generate(self, state: RAGState) -> str:
        return "refuse" if state.get("generator_declined") else "verify"

    def route_after_verify(self, state: RAGState) -> str:
        if state.get("verified"):
            return "finalize"
        if state.get("generation_attempts", 0) < self.wf.max_generation_attempts:
            return "generate"
        return "finalize_unverified"

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _format_evidence(evidence: list[dict], chunks: list[Chunk]) -> str:
        label = {c.chunk_id: f"P{i}" for i, c in enumerate(chunks, 1)}
        lines = [f"- [{label.get(e['chunk_id'], '?')}] {e['quote']}" for e in evidence]
        return "\n".join(lines) or "- (none)"

    @staticmethod
    def _resolve_citations(text: str, chunks: list[Chunk]) -> tuple[str, list[dict]]:
        cited: list[Chunk] = []

        def repl(match: re.Match) -> str:
            refs = []
            for label in re.findall(r"P(\d+)", match.group(1)):
                i = int(label) - 1
                if 0 <= i < len(chunks):
                    c = chunks[i]
                    if c not in cited:
                        cited.append(c)
                    refs.append(f"{c.doc}#{c.anchor}")
                else:
                    refs.append(f"invalid:P{label}")
            return "[" + ", ".join(refs) + "]"

        answer = _LABEL_GROUP.sub(repl, text)
        citations = [{"doc": c.doc, "location": c.location, "chunk_id": c.chunk_id} for c in cited]
        if "invalid:P" in answer:  # a label outside the retained set fails verification
            citations.append({"doc": "?", "location": "invalid citation", "chunk_id": "invalid"})
        return answer, citations

    # ---------------------------------------------------------------- build
    def build(self):
        g = StateGraph(RAGState)
        for name in ("retrieve", "grade", "rewrite", "generate", "verify",
                     "refuse", "finalize", "finalize_unverified"):
            g.add_node(name, _timed(name, getattr(self, name)))
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.route_after_grade,
                                {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"})
        g.add_edge("rewrite", "retrieve")
        g.add_conditional_edges("generate", self.route_after_generate,
                                {"verify": "verify", "refuse": "refuse"})
        g.add_conditional_edges("verify", self.route_after_verify,
                                {"finalize": "finalize", "generate": "generate",
                                 "finalize_unverified": "finalize_unverified"})
        for terminal in ("refuse", "finalize", "finalize_unverified"):
            g.add_edge(terminal, END)
        return g.compile()


def _strip_citations(text: str) -> str:
    return re.sub(r"\[[^\]]*\]", " ", text).strip()


def initial_state(question: str, cfg: AppConfig) -> RAGState:
    return RAGState(question=question, query=question, top_k=cfg.retrieval.top_k, retries=0,
                    retrieved=[], missing_terms=[], evidence=[], retained=[], sufficient=None, sufficiency_reason="",
                    answer="", citations=[], generator_declined=False, generation_attempts=0,
                    verified=None, verification_notes="", refused=False, termination="",
                    trace=[])


def run_query(graph: Any, cfg: AppConfig, question: str) -> dict:
    """Run one question through the compiled graph and always return a defined outcome."""
    from langgraph.errors import GraphRecursionError

    t0 = time.perf_counter()
    try:
        final = graph.invoke(initial_state(question, cfg),
                             config={"recursion_limit": cfg.workflow.recursion_limit})
    except LLMUnavailable:
        raise  # the API turns this into a 503
    except GraphRecursionError:
        final = {**initial_state(question, cfg), "refused": True, "termination": "retry_limit",
                 "answer": "The request hit the workflow's step limit and was stopped."}
    except Exception as exc:  # noqa: BLE001 - any failure must still end in a defined outcome
        final = {**initial_state(question, cfg), "refused": True, "termination": "error",
                 "answer": f"The request failed: {type(exc).__name__}: {str(exc)[:200]}"}
    latency = round(time.perf_counter() - t0, 3)
    return {
        "answer": final.get("answer", ""),
        "refused": bool(final.get("refused", False)),
        "citations": final.get("citations", []),
        "retrieved": final.get("retrieved", []),
        "retained": final.get("retained", []),
        "verified": final.get("verified"),
        "retries": int(final.get("retries", 0)),
        "termination": final.get("termination") or "error",
        "latency_s": latency,
        "trace": final.get("trace", []),
    }
