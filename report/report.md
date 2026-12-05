---
title: "Offline RAG assistant over Python documentation"
subtitle: "AI/ML Engineer II take-home, Commtel Networks · Biswajit Jena · 5 Dec 2026"
---

# 1. Architecture and what I rejected

A standalone `ingest.py` parses pinned Sphinx HTML of four Python 3.12.16 library pages
(`datetime`, `pathlib`, `os.path`, `itertools`), chunks it by structure, embeds the chunks with
`bge-small-en-v1.5` and stores them in SQLite (text + metadata) plus a NumPy matrix (vectors).
The FastAPI service compiles one LangGraph `StateGraph` at startup. The local LLM
(`qwen2.5:3b`, 4-bit, Ollama) only does four narrow jobs: quote evidence, rewrite a query,
write the answer, quote support for each claim. Every LLM judgement that can be checked in code
is checked in code. Everything runs with the network off.

![Compiled graph (docs/graph.png). Dotted edges are conditional.](graph.png){ width=40% }

| Decision | Options considered | Chosen | Deciding reason |
|---|---|---|---|
| Sufficiency | LLM yes/no; per-passage LLM calls; similarity threshold; **API-name gate + quoted evidence checked in code** | last | Run 1 used an LLM yes/no grader: 11/16 answerable questions refused although the gold passage was retained for 15/16. A 3B model copies sentences far more reliably than it judges, and a copy can be verified |
| Verification | none; LLM yes/no; **claim-by-claim quoted support checked in code** | last | the yes/no verifier accepted `%W` for the ISO week (gold: `%V`) |
| Retrieval | dense; BM25; **hybrid (RRF)** | hybrid | identifiers and format codes are lexical, paraphrased questions are semantic; hybrid was never worse than either alone (Section 3) |
| Vector store | Chroma, FAISS, **SQLite + NumPy** | last | 455 chunks: exact dot product < 1 ms, nothing extra to run or tune |
| Verify failure | disclose; **refuse** (configurable) | refuse | a confidently wrong cited answer costs a developer more than a refusal |
| Retries | 0 / **1** / 2 rewrites | 1 (k 6 → 10) | each retry adds ~8 s on this hardware |

# 2. State schema and termination

`RAGState` (`rag/state.py`) is a `TypedDict`. State holds chunk ids, never passage text, so it
stays small and every cited id can be checked against what was retained.

| Field | Written by | Read by | Why |
|---|---|---|---|
| `question` | caller | grade, rewrite, generate, verify, refuse | original question, never changed |
| `query`, `top_k` | caller, rewrite | retrieve, refuse | current search query; k widens on retry |
| `retries` | rewrite | route_after_grade, retrieve | bounds the retrieval loop; returned |
| `retrieved` | retrieve | grade | ranked candidates (scored as hit@k) |
| `missing_terms` | grade | refuse | API names in the question that no retrieved passage mentions |
| `evidence` | grade | generate | quotes the LLM copied **and** code found in a passage |
| `retained` | grade | generate, verify | passages that supplied verified evidence |
| `sufficient`, `sufficiency_reason` | grade | route_after_grade, rewrite, refuse | the explicit decision routed on; the reason guides the rewrite and the refusal text |
| `answer`, `citations` | generate, finalize*, refuse | verify, caller | P-labels mapped back to chunk ids |
| `generator_declined` | generate | route_after_generate, refuse | generator returned `NOT_COVERED` |
| `generation_attempts` | generate | route_after_verify | bounds the regenerate loop |
| `verified`, `verification_notes` | verify | route_after_verify, generate, finalize_unverified | result; notes feed the regeneration |
| `refused`, `termination` | refuse, finalize, finalize_unverified | caller | outcome and reason |
| `trace` (append) | every node | evaluate.py | node visits with timings |

**Every path ends.** `answered` (verified); `refused_no_context` (insufficient after
`max_retries`, or generator declined); `refused_unverified` (verification failed
`max_generation_attempts` = 2 times; `answered_unverified` in disclose mode); `retry_limit`
(LangGraph `recursion_limit` backstop, unreachable by design); `error` (any exception caught in
`run_query`); `timeout` (HTTP 504 at the API). Both cycles have counters checked by their
routers; tests drive every path with a scripted fake LLM, including adversarial input.

# 3. Chunking and retrieval

Sphinx HTML keeps structure, so the chunker never cuts blind. **API entries**: one chunk per
`<dl class="py ...">` with signature, description and its version notes (nested methods become
their own chunks). Example, `os.path::os.path.getmtime::0`:
`os.path.getmtime(path) / Return the time of last modification of path. ... / Changed in version 3.6: Accepts a path-like object.`
**Tables**: one chunk per row as `header: cell` pairs with the section title, plus the whole table
when short. Example: `Table in 'strftime() and strptime() Format Codes'. Directive: %V; Meaning: ISO 8601 week as a decimal number with Monday as the first day of the week. ...`
**Prose**: per-section windows (1200 chars, 150 overlap) that never cross a heading.
Counts: datetime 238, pathlib 115, os.path 36, itertools 66 (113+69+34+21 entries, 113 table rows).
Metadata: doc, section id/title, HTML anchor, entry type, version notes. Citations are
`doc#anchor`, which opens the docs at the exact entry.

**Gold matching**: a chunk matches a gold passage if the documents match and the quote,
lower-cased without punctuation, is a substring of the chunk, or ≥ 80% of its words occur in it.

| Retriever (original question, no rewrite) | single (9) | table (4) | multi, ≥1 gold (2) | multi, all gold (2) | version (1) |
|---|---|---|---|---|---|
| dense, k=6 | 9 | 4 | 2 | 2 | 1 |
| BM25, k=6 | 9 | 4 | 2 | **1** | 1 |
| hybrid (RRF), k=6 | 9 | 4 | 2 | 2 | 1 |

Retrieval is not the bottleneck on this set: every gold passage is in the top 6. BM25 alone
loses one half of a multi-document question. Structure-aware chunking is what makes the table
lookups work: each format code and each pathlib/os mapping is a retrievable unit.

# 4. Grading, recovery, refusal, verification

* **Sufficiency (explicit, in state).** First, an *API-name gate with no LLM*: names such as
  `shutil.copytree`, `dirs_exist_ok`, `time.monotonic()` must appear in a retrieved passage
  (a suffix of two or more components counts, so `pathlib.Path.mkdir` matches `Path.mkdir`).
  Then, *evidence*: the LLM copies the sentences that answer the question; a quote is kept only
  if code finds it in a passage. Sufficient = no missing names and ≥ 1 verified quote.
  Median cost 7.1 s; 0 s when the gate fires.
* **Recovery**: one LLM query rewrite guided by the grader's reason, fused (RRF) with the
  original query, k widened 6 → 10 (median 0.7 s plus a second grade).
* **Refusal** names the documents held, the query searched and what was missing.
* **Generation** sees only retained passages (labels P1..Pn) plus the verified evidence;
  `NOT_COVERED` routes to refusal. Median 2.1 s.
* **Verification**: deterministic first (≥ 1 citation, every citation retained); then the LLM
  lists claims with a copied supporting sentence; a claim passes if its support, or the claim
  itself, is found in a cited passage. Failure regenerates once with the unsupported claims as
  feedback, then refuses. Median 5.9 s.

# 5. Evaluation results (`results.jsonl`, run 3)

| Measure | Run 1 (yes/no grader) | **Run 3 (final)** |
|---|---|---|
| Answerable answered (of 16) | 5 | **15** |
| Answerable wrongly refused | 11 | **1** (md01) |
| Unanswerable refused (of 4) | 4 | **4** (3 by the name gate in ~1 s) |
| Gold passage in `retrieved` / `retained` (16) | 16 / 15 | 16 / 15 |
| Median / p95 latency | 12.2 s / 17.7 s | **16.3 s / 34.5 s** |
| Terminations | 5 answered, 13 no_context, 2 unverified | 15 answered, 3 no_context, 2 unverified |

`retained` misses one gold passage: md02's pathlib half. Run 2 (the same design before two
verifier fixes) answered 11/16; the fixes ignore non-claim fragments (`...`, bare tags) and
accept claims copied verbatim from a cited passage.

**Groundedness.** I checked every claim of the 15 non-refused answers by hand against its cited passage: 15/15 supported, none contradicted. Two answers are incomplete rather than wrong (md02 omits the pathlib half; vd01 states the deprecation without an explicit "No").

**Three traced failures**

| Question | Retrieval and grader | Generator and verifier | Single change that would fix it |
|---|---|---|---|
| md01, file mtime as aware UTC datetime (wrongly refused) | both gold passages in the top 6, but the grader quoted only the `utcfromtimestamp` entry, not `getmtime` | answer built from one half; verifier returned no usable claims twice → `refused_unverified` (34.5 s) | split multi-part questions into sub-questions and require evidence for each |
| md02, splitext + pathlib equivalent (incomplete) | grader quoted the `splitext` example; after a rewrite still no quote from the pathlib table row | answered only the os.path half: correct and verified, but incomplete | same: per-sub-question evidence (would also catch partial answers) |
| un02, `os.scandir()` as context manager (right outcome, costly path) | gate passed because `Path.walk` mentions `os.scandir()`; grader quoted an unrelated `os.path` module sentence | generator wrote "does not mention..." instead of `NOT_COVERED`; verifier rejected twice (25.6 s) | require each evidence quote to contain a key term of the question |

# 6. Cost of running locally, and next steps

**Hardware caveat.** Numbers were measured on an Apple-silicon Mac, where Ollama uses the GPU
(Metal). The target is a 4-core CPU-only server, where a 3B model is slower, so the 16.3 s median
does not prove the 20 s budget there. To meet it: skip the LLM verifier when every claim is a
verbatim copy (code already proves it), cut grade passages from 6 to 4, and cap `num_predict`.
With a GPU the current design fits easily.

**What the 3B model cost.** Yes/no judgements were unreliable in both directions (Run 1), so
the design moved every judgement to "copy text, then check in code". The remaining weakness is
multi-part questions (md01, md02). With two more weeks: question decomposition with
per-part evidence; a cross-encoder reranker (`bge-reranker-base`) instead of LLM grading;
skipping LLM verification for verbatim claims; 60+ questions with a second annotator; a 7B
model only for verification if a GPU is available.
