"""Build the local index from the pinned documentation copies.

Usage:  python ingest.py [--config config.yaml]
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime, timezone

from rag.chunking import chunk_html
from rag.config import load_config
from rag.embeddings import make_embedder
from rag.store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    t0 = time.perf_counter()
    corpus_dir = cfg.path(cfg.corpus.dir)
    chunks, per_doc = [], []
    for src in cfg.corpus.documents:
        html = (corpus_dir / src.file).read_text(encoding="utf-8")
        doc_chunks = chunk_html(src.id, html, cfg.chunking)
        chunks.extend(doc_chunks)
        kinds = Counter(c.kind for c in doc_chunks)
        per_doc.append({"doc": src.id, "file": src.file, "version": src.version, "url": src.url,
                        "chunk_count": len(doc_chunks), "kinds": dict(kinds)})
        print(f"{src.id:<10} {len(doc_chunks):>4} chunks  {dict(kinds)}")

    embedder = make_embedder(cfg)
    vectors = embedder.embed_documents([c.embedding_text() for c in chunks])
    manifest = {
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": embedder.name,
        "embedding_dim": int(vectors.shape[1]),
        "chunking": cfg.chunking.model_dump(),
        "documents": per_doc,
    }
    VectorStore.save(cfg.path(cfg.index.dir), chunks, vectors, manifest)
    print(f"Indexed {len(chunks)} chunks ({vectors.shape[1]}-dim, {embedder.name}) "
          f"into {cfg.path(cfg.index.dir)} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
