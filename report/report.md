---
title: "Offline RAG assistant over Python documentation"
subtitle: "AI/ML Engineer II take-home, Commtel Networks"
author: "Biswajit Jena"
---

<!-- Draft. Sections 1-4 and 6 describe the design as built. Fill every [[...]] from
eval/metrics.md, eval/retrieval_ablation.md, eval/traces.jsonl and your manual groundedness
pass, then export to PDF (max 5 pages). -->

# 1. Architecture and what I rejected

Ingestion is a standalone script: parse the pinned Sphinx HTML, chunk it by structure, embed with
`bge-small-en-v1.5`, and store chunks in SQLite plus embeddings in a NumPy matrix. The service
compiles one LangGraph `StateGraph` at startup and serves it with FastAPI. The local LLM
(`qwen2.5:3b`, 4-bit, Ollama) is used for four narrow jobs: grade, rewrite, generate, verify.

```
START -> retrieve -> grade --sufficient--> generate --answer--> verify --supported--> finalize -> END
                       |                     |                   |
                       |                     NOT_COVERED         unsupported & attempts left -> generate
                       |                     v                   unsupported & attempts used -> finalize_unverified -> END
                       |--insufficient & retries left--> rewrite -> retrieve
                       |--insufficient & retries used--> refuse -> END
```

**Rejected alternatives**

| Decision | Options | Chosen | Deciding reason |
|---|---|---|---|
| Vector store | Chroma, FAISS, SQLite + NumPy | SQLite + NumPy | ~450 chunks: an exact dot product is < 1 ms; no extra service or index to tune |
| Retrieval | dense only, BM25 only, hybrid | hybrid (RRF) | identifiers and format codes (`%V`, `getctime`) are lexical; dense alone confuses near-identical entries ([[ablation numbers]]) |
| Sufficiency grading | one LLM call per passage, one batched call, score threshold | one batched JSON call | per-passage calls cost ~6x latency on 4 CPU cores; a similarity threshold cannot tell "mentions the function" from "answers the question" |
| Verification | none, LLM judge only, deterministic + LLM | deterministic citation check, then LLM | the citation check is free and catches answers with no citation or a citation to a passage that was never retained |
| Verify failure | disclose, refuse | refuse (configurable) | a wrong answer with a citation is worse for a developer than a refusal |
| Retries | 0, 1, 2 | 1 rewrite (k widened 6 to 10) | each retry adds two LLM calls; one retry keeps the median inside the 20 s budget |

# 2. State schema and termination

State is a `TypedDict` (`rag/state.py`). Passage text is never stored in state, only chunk ids,
so state stays small and every cited id can be checked against what was retained.

| Field | Written by | Read by | Why it exists |
|---|---|---|---|
| `question` | caller | grade, rewrite, generate, verify, refuse | the original question, never modified |
| `query` | caller, rewrite | retrieve, rewrite, refuse | current search query |
| `top_k` | caller, rewrite | retrieve | widened on a corrective retry |
| `retries` | rewrite | route_after_grade, retrieve, refuse | bounds the retrieval loop; returned to the caller |
| `retrieved` | retrieve | grade | ranked candidates (returned for hit@k) |
| `retained` | grade | route, generate, verify | what survived grading; the only passages generation may use |
| `sufficient` | grade | route_after_grade | the explicit sufficiency decision that is routed on |
| `sufficiency_reason` | grade | rewrite, refuse | tells the rewrite what was missing; explains a refusal |
| `answer`, `citations` | generate, finalize_unverified, refuse | verify, caller | the output; citations map P-labels back to chunk ids |
| `generator_declined` | generate | route_after_generate, refuse | the generator found no answer in retained passages |
| `generation_attempts` | generate | route_after_verify | bounds the regenerate loop |
| `verified`, `verification_notes` | verify | route_after_verify, generate, finalize_unverified | verification result; notes are fed back into regeneration |
| `refused`, `termination` | refuse, finalize, finalize_unverified | caller | outcome and reason |
| `trace` (append-only) | every node | caller, evaluate.py | node visits and timings |

**How each request ends:** `answered` (verified answer); `refused_no_context` (grader
still insufficient after `max_retries`, or the generator declined); `refused_unverified`
(verification failed `max_generation_attempts` times; `answered_unverified` if
`on_verify_fail: disclose`); `retry_limit` (LangGraph recursion backstop, unreachable by
design); `error` (any exception, caught in `run_query`); `timeout` (API level, HTTP 504).
Both cycles have counters checked by their routers, so there is no input that loops.

# 3. Chunking and retrieval

The HTML is Sphinx output, so structure is explicit. Three chunk types:

* **API entries**: one chunk per `<dl class="py ...">` (signature + description + its
  "Changed in version" notes). Methods nested in a class become their own chunks.
  Example: [[paste the os.path.getmtime chunk]]
* **Table rows**: one chunk per row, serialised as `header: cell` pairs with the section title,
  plus the whole table when it is short. Example:
  `Table in 'strftime() and strptime() Format Codes'. Directive: %V; Meaning: ISO 8601 week as a decimal number with Monday as the first day of the week. ...`
* **Prose**: per-section windows (1200 characters, 150 overlap) that never cross a heading.

Metadata on every chunk: document, section id and title, HTML anchor, entry type, version
notes and the versions they mention. Citations are `doc#anchor`, which opens the docs at the
exact entry.

Counts: [[from `python ingest.py`]]. Retrieval comparison (`eval/retrieval_ablation.md`):
[[table: dense vs BM25 vs hybrid, hit@6 and hit@10 per category]].

# 4. Grading, recovery, refusal and verification

* **Sufficiency**: one JSON call returns relevant passage labels, `sufficient` and a reason.
  Sufficient requires at least one retained passage *and* an explicit `true`; unparseable
  output counts as insufficient. Cost: [[median ms of grade from traces]].
* **Recovery**: the LLM rewrites the query with exact API names, guided by the grader's reason;
  retrieval fuses the rewritten and original queries with k widened from 6 to 10. One retry.
* **Refusal**: names the documents held and the query searched, and says what was missing.
* **Generation**: only retained passages, labelled P1..Pn; every sentence must cite a label;
  `NOT_COVERED` routes to refusal.
* **Verification**: deterministic first (at least one citation, every citation retained), then
  an LLM support check. Failure regenerates once with the checker's notes, then refuses.
  Cost: [[median ms of verify]].

# 5. Evaluation results

[[Paste eval/metrics.md: hit@6 in retrieved and retained per category, matching method,
refusals 4 unanswerable, wrong refusals of 16 answerable, median and p95 latency.]]

**Groundedness (manual):** [[n of m non-refused answers fully supported; I checked each claim
by hand in eval/groundedness_manual.csv]].

**Three traced failures** (from `results.jsonl` and `eval/traces.jsonl`):

| Question | Retrieved / grader decision | Generator | Single fix |
|---|---|---|---|
| [[id]] | [[...]] | [[...]] | [[...]] |
| [[id]] | [[...]] | [[...]] | [[...]] |
| [[id]] | [[...]] | [[...]] | [[...]] |

# 6. Cost of running locally, and next steps

A 3B model at 4-bit makes grading and verification the weak links: [[observed issues, e.g.
lenient grading on near-miss passages]]. Each LLM call costs [[x]] s on this CPU, so the design
spends at most four calls on the happy path. With a GPU or two more weeks: a cross-encoder
reranker (`bge-reranker-base`) instead of LLM grading, a 7B model for verification only,
claim-level verification with sentence-to-passage alignment, a larger question set with a
second annotator, and caching of embeddings for repeated queries.
