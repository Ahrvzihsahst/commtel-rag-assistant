"""Run the 20-question set through the workflow and regenerate results.jsonl.

Usage:
  python evaluate.py                    # full run: results.jsonl + eval/metrics.{json,md}
  python evaluate.py --retrieval-only   # dense vs BM25 vs hybrid comparison, no LLM needed

Also writes eval/traces.jsonl (node visits and timings per question) and
eval/groundedness_manual.csv, a sheet for the manual claim-by-claim groundedness check.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rag.config import load_config
from rag.evaluation import ANSWERABLE, all_gold_hit, gold_hit, summarise, summary_markdown

ROOT = Path(__file__).resolve().parent
RESULT_FIELDS = ("answer", "refused", "citations", "retrieved", "retained", "verified",
                 "retries", "termination", "latency_s")


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_ablation(cfg, questions: list[dict], out_dir: Path) -> None:
    from rag.embeddings import make_embedder
    from rag.retrieval import Retriever
    from rag.store import VectorStore

    store = VectorStore.load(cfg.path(cfg.index.dir))
    retriever = Retriever(store, make_embedder(cfg), cfg.retrieval)
    ks = sorted({cfg.retrieval.top_k, cfg.retrieval.top_k_retry})
    rows = []
    for mode in ("dense", "bm25", "hybrid"):
        for k in ks:
            row = {"mode": mode, "k": k}
            for cat in ANSWERABLE:
                qs = [q for q in questions if q["category"] == cat]
                hits = sum(gold_hit(retriever.search([q["question"]], k, mode), q["gold_passages"],
                                    store.get_many) for q in qs)
                row[cat] = f"{hits}/{len(qs)}"
            md = [q for q in questions if q["category"] == "multi_document"]
            row["multi_document_all_gold"] = f"{sum(all_gold_hit(retriever.search([q['question']], k, mode), q['gold_passages'], store.get_many) for q in md)}/{len(md)}"
            rows.append(row)
    header = ["mode", "k", *ANSWERABLE, "multi_document_all_gold"]
    lines = ["# Retrieval comparison (original question only, no rewrite)", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(r[h]) for h in header) + " |" for r in rows]
    (out_dir / "retrieval_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--questions", default=str(ROOT / "questions.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results.jsonl"))
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = load_questions(Path(args.questions))
    out_dir = ROOT / "eval"
    out_dir.mkdir(exist_ok=True)

    if args.retrieval_only:
        retrieval_ablation(cfg, questions, out_dir)
        return

    from rag.llm import LLMUnavailable
    from rag.service import load_services

    services = load_services(cfg=cfg)
    try:
        services.llm.ping()
    except LLMUnavailable as exc:
        sys.exit(f"LLM unavailable: {exc}")

    results: dict[str, dict] = {}
    with open(args.out, "w", encoding="utf-8") as fout, \
            open(out_dir / "traces.jsonl", "w", encoding="utf-8") as ftrace:
        for i, q in enumerate(questions, 1):
            res = services.ask(q["question"])  # the category is never passed to the system
            results[q["id"]] = res
            row = {"id": q["id"], **{k: res[k] for k in RESULT_FIELDS}}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            ftrace.write(json.dumps({"id": q["id"], "trace": res["trace"]}) + "\n")
            print(f"[{i:>2}/{len(questions)}] {q['id']:<5} {res['termination']:<20} "
                  f"retries={res['retries']} verified={res['verified']} {res['latency_s']:.1f}s")

    metrics = summarise(questions, results, services.store.get_many)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    md = summary_markdown(metrics, cfg.retrieval.top_k)
    (out_dir / "metrics.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    with open(out_dir / "groundedness_manual.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "termination", "answer", "cited_chunk_ids",
                    "claim", "supported_by_cited_passage (Y/N)", "notes"])
        for q in questions:
            r = results[q["id"]]
            if not r["refused"]:
                w.writerow([q["id"], q["category"], r["termination"], r["answer"],
                            " ".join(c["chunk_id"] for c in r["citations"]), "", "", ""])
    print(f"Wrote {args.out}, eval/metrics.md, eval/traces.jsonl, eval/groundedness_manual.csv")


if __name__ == "__main__":
    main()
