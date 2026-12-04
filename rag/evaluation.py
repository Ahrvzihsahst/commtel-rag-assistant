"""Scoring helpers for evaluate.py: matching gold passages to chunks, and aggregate metrics.

Gold passages are quotes copied from the documentation, while chunk boundaries are ours, so a
quote is matched to a chunk (same document required) when either
  (a) the quote, lower-cased with all non-alphanumeric characters removed, is a substring of the
      chunk text normalised the same way, or
  (b) at least 80% of the quote's word tokens appear in the chunk (covers quotes that span a
      table row whose cells we serialise as "header: cell" pairs).
"""
from __future__ import annotations

import re
import statistics

from .chunking import Chunk

ANSWERABLE = ("single_passage", "table_lookup", "multi_document", "version_dependent")
TOKEN_COVERAGE = 0.8


def _squash(text: str) -> str:
    return re.sub(r"[^0-9a-z%]+", "", text.lower())


def _words(text: str) -> list[str]:
    return re.findall(r"%?[0-9a-z_]+", text.lower())


def chunk_matches_quote(chunk: Chunk, doc: str, quote: str) -> bool:
    if chunk.doc != doc:
        return False
    if _squash(quote) in _squash(chunk.text):
        return True
    q = _words(quote)
    if not q:
        return False
    present = set(_words(chunk.text))
    return sum(w in present for w in q) / len(q) >= TOKEN_COVERAGE


def gold_hit(chunk_ids: list[str], gold_passages: list[dict], lookup) -> bool:
    """True if at least one gold passage is matched by at least one of the chunk ids."""
    chunks = lookup(chunk_ids)
    return any(chunk_matches_quote(c, g["doc"], g["quote"]) for g in gold_passages for c in chunks)


def all_gold_hit(chunk_ids: list[str], gold_passages: list[dict], lookup) -> bool:
    """True if every gold passage is matched (used for multi_document questions)."""
    chunks = lookup(chunk_ids)
    return all(any(chunk_matches_quote(c, g["doc"], g["quote"]) for c in chunks) for g in gold_passages)


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.0f}%)" if den else "n/a"


def summarise(questions: list[dict], results: dict[str, dict], lookup) -> dict:
    by_cat: dict[str, dict] = {}
    for q in questions:
        r = results[q["id"]]
        cat = by_cat.setdefault(q["category"], {"n": 0, "hit_retrieved": 0, "hit_retained": 0,
                                                "all_gold_retrieved": 0, "refused": 0})
        cat["n"] += 1
        cat["refused"] += int(r["refused"])
        if q["gold_passages"]:
            cat["hit_retrieved"] += int(gold_hit(r["retrieved"], q["gold_passages"], lookup))
            cat["hit_retained"] += int(gold_hit(r["retained"], q["gold_passages"], lookup))
            cat["all_gold_retrieved"] += int(all_gold_hit(r["retrieved"], q["gold_passages"], lookup))

    unans = [q for q in questions if q["category"] == "unanswerable"]
    ans = [q for q in questions if q["category"] != "unanswerable"]
    lat = sorted(results[q["id"]]["latency_s"] for q in questions)
    p95 = lat[min(len(lat) - 1, max(0, round(0.95 * len(lat)) - 1))] if lat else None
    terminations: dict[str, int] = {}
    for q in questions:
        t = results[q["id"]]["termination"]
        terminations[t] = terminations.get(t, 0) + 1
    return {
        "per_category": by_cat,
        "unanswerable_refused": sum(results[q["id"]]["refused"] for q in unans),
        "unanswerable_total": len(unans),
        "answerable_wrongly_refused": sum(results[q["id"]]["refused"] for q in ans),
        "answerable_total": len(ans),
        "verified_true": sum(results[q["id"]]["verified"] is True for q in questions),
        "latency_median_s": statistics.median(lat) if lat else None,
        "latency_p95_s": p95,
        "terminations": terminations,
    }


def summary_markdown(m: dict, k: int) -> str:
    lines = [f"## Retrieval (hit@{k}: at least one gold passage present)", "",
             "| Category | n | hit in `retrieved` | hit in `retained` | all gold passages retrieved |",
             "|---|---|---|---|---|"]
    for cat in ANSWERABLE:
        c = m["per_category"].get(cat)
        if c:
            lines.append(f"| {cat} | {c['n']} | {_pct(c['hit_retrieved'], c['n'])} | "
                         f"{_pct(c['hit_retained'], c['n'])} | {_pct(c['all_gold_retrieved'], c['n'])} |")
    lines += ["", "## Refusal behaviour", "",
              f"- Unanswerable questions refused: {_pct(m['unanswerable_refused'], m['unanswerable_total'])}",
              f"- Answerable questions wrongly refused: {_pct(m['answerable_wrongly_refused'], m['answerable_total'])}",
              f"- Answers that passed verification: {m['verified_true']}",
              "", "## Latency", "",
              f"- Median: {m['latency_median_s']:.1f} s" if m["latency_median_s"] is not None else "- Median: n/a",
              f"- p95: {m['latency_p95_s']:.1f} s" if m["latency_p95_s"] is not None else "- p95: n/a",
              "", "## Terminations", ""]
    lines += [f"- {k_}: {v}" for k_, v in sorted(m["terminations"].items())]
    return "\n".join(lines) + "\n"
