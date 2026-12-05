# Offline RAG assistant over Python documentation

A retrieval-augmented question-answering service that answers developer questions about Python
**only from a pinned local copy of the documentation**, cites the exact section it used, and
refuses when the documentation it holds does not cover the question. Everything runs on a
CPU-only machine with no network: a LangGraph workflow (retrieve, grade sufficiency,
rewrite/retry, generate, verify) behind a FastAPI service, with a local LLM served by Ollama and
local embeddings.

## Corpus

Python **3.12.16** documentation, saved from the official offline HTML archive
(`python-3.12-docs-html.zip`, https://docs.python.org/3.12/download.html) on 2026-12-04.
Nothing is fetched at runtime. Details are in [`corpus/SOURCES.md`](corpus/SOURCES.md).

| Doc | Source URL (same version) | Why it makes the task hard |
|---|---|---|
| `datetime` | https://docs.python.org/3.12/library/datetime.html | strftime/strptime format-code **tables**; many **version notes** (`utcnow()` deprecated in 3.12) |
| `pathlib` | https://docs.python.org/3.12/library/pathlib.html | pathlib-to-os correspondence **table**; **overlaps** with `os.path` |
| `os.path` | https://docs.python.org/3.12/library/os.path.html | dozens of **near-identical entries** (`getmtime`/`getctime`/`getatime`, `isfile`/`isdir`/`islink`) |
| `itertools` | https://docs.python.org/3.12/library/itertools.html | summary tables and many similar iterator functions |

The 20 evaluation questions are in [`questions.jsonl`](questions.jsonl) (9 single_passage,
4 table_lookup, 2 multi_document, 1 version_dependent, 4 unanswerable). They were committed
together with the corpus before any workflow code (see `git log`).

## Setup (once, with network)

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
# cache the embedding model inside the project so later runs are fully offline
python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5', cache_folder='models')"
```

After this, unplug the network: nothing below needs it (`runtime.offline: true` in
`config.yaml` sets `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`).

## The three commands

| Step | Command |
|---|---|
| Ingest (build the index) | `python ingest.py` |
| Serve | `uvicorn rag.api:app --host 0.0.0.0 --port 8000` |
| Evaluate (regenerates `results.jsonl`) | `python evaluate.py` |

Extras: `python evaluate.py --retrieval-only` (dense vs BM25 vs hybrid, no LLM needed),
`python scripts/render_graph.py` (writes `docs/graph.mmd` from the compiled graph),
`pytest` (chunking, retrieval, every graph path and every API status code, using a scripted
fake LLM, so no Ollama is needed).

## API

`POST /query`, body `{"question": "..."}`. Returns the `results.jsonl` fields (minus `id`) plus
a `request_id`.

```bash
curl -s localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "Is datetime.utcnow() still recommended in Python 3.12?"}'
```

```json
{
  "answer": "Deprecated since version 3.12: Use datetime.now() with UTC instead.",
  "refused": false,
  "citations": [{"doc": "datetime", "location": "datetime Objects (#datetime.datetime.utcnow)",
                 "chunk_id": "datetime::datetime.datetime.utcnow::0"}],
  "retrieved": ["datetime::datetime.datetime.utcnow::0", "datetime::datetime.datetime.utcfromtimestamp::0",
                "datetime::time-objects::3", "datetime::datetime.datetime.now::0",
                "datetime::tzinfo-objects::10", "datetime::datetime.datetime.utcoffset::0"],
  "retained": ["datetime::datetime.datetime.utcnow::0"],
  "verified": true,
  "retries": 0,
  "termination": "answered",
  "latency_s": 7.176,
  "request_id": "8d8068d0-7a8f-4086-8f3c-2416ed262b2e"
}
```
*(Real response from the API smoke test.)*

| Status | When |
|---|---|
| 200 | answered, or refused (`"refused": true`, `termination` says why) |
| 400 | body is not valid JSON |
| 415 | `Content-Type` is not `application/json` |
| 422 | `question` missing, not a string, shorter than 3 or longer than 1000 characters |
| 503 | index not built, or Ollama/model unavailable (clear message, no stack trace) |
| 504 | request exceeded `api.request_timeout_s`; body includes `"termination": "timeout"` |
| 500 | unexpected error, JSON body, details only in the server log |

`GET /documents` lists each indexed document with its chunk count, ingestion timestamp,
version and source URL.

## Configuration

Everything tunable is in [`config.yaml`](config.yaml): model names, paths, chunk sizes,
`top_k`, retry and regeneration limits, timeouts. The LLM (`rag/llm.py`) and the embedder
(`rag/embeddings.py`) sit behind small interfaces chosen by `llm.provider` and
`embeddings.provider`, so swapping models is a config change.

| Role | Default | Alternatives already wired |
|---|---|---|
| LLM | `qwen2.5:3b` (Ollama, 4-bit) | any Ollama model, e.g. `llama3.2:3b`, `phi3.5` |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers, CPU) | `provider: ollama` with `nomic-embed-text` |
| Vector store | SQLite (chunks + metadata) + NumPy matrix, in `vectorstore/` | n/a |

## Layout

```
config.yaml           all parameters
ingest.py             standalone ingestion: parse HTML -> chunk -> embed -> store
evaluate.py           runs questions.jsonl -> results.jsonl, eval/metrics.md, traces
rag/chunking.py       structure-aware chunking (API entries, table rows, prose windows)
rag/store.py          SQLite + NumPy store, BM25
rag/retrieval.py      dense, BM25, hybrid (reciprocal rank fusion)
rag/state.py          typed graph state
rag/graph.py          LangGraph workflow, routers, run_query()
rag/prompts.py        the four prompts
rag/llm.py            LLM interface + Ollama client
rag/embeddings.py     embedder interface + sentence-transformers / Ollama / hashing (tests)
rag/api.py            FastAPI app
docs/graph.mmd        Mermaid rendering of the compiled graph
report/report.pdf     write-up
tests/                pytest suite (fake LLM, no network)
```

## Measured on my machine

| | |
|---|---|
| Machine | Apple-silicon Mac (arm64); Ollama runs the model on the Apple GPU (Metal) |
| Models | qwen2.5:3b (Ollama, 4-bit) / BAAI/bge-small-en-v1.5 (CPU) |
| Index | 455 chunks, built in ~9 s |
| Median / p95 latency per question (20 questions) | 16.3 s / 34.5 s |
| Startup until `/documents` answers | 6 s |
| Results | 15/16 answerable answered and verified, 1 wrongly refused; 4/4 unanswerable refused (see `eval/metrics.md`) |

The target server is CPU-only with 4 cores, which is slower than this Mac's GPU path; the report
(section 6) says what I would cut to stay inside 20 s there.

Evaluation history is kept in `eval/run1_*` (LLM yes/no grader: 5/16 answered) and
`eval/run2_*` (quoted evidence, before two verifier fixes: 11/16); the current files are run 3.

## Time spent
15 Hours
