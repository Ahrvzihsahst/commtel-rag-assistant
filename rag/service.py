"""Builds the long-lived objects once (store, embedder, retriever, LLM client, compiled graph)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig, load_config
from .embeddings import Embedder, make_embedder
from .graph import Workflow, run_query
from .llm import LLMClient, make_llm
from .retrieval import Retriever
from .store import VectorStore


@dataclass
class Services:
    cfg: AppConfig
    store: VectorStore
    embedder: Embedder
    retriever: Retriever
    llm: LLMClient
    graph: Any

    def ask(self, question: str) -> dict:
        return run_query(self.graph, self.cfg, question)


def load_services(config_path: str | Path | None = None, *, cfg: AppConfig | None = None,
                  embedder: Embedder | None = None, llm: LLMClient | None = None) -> Services:
    cfg = cfg or load_config(config_path)
    store = VectorStore.load(cfg.path(cfg.index.dir))
    embedder = embedder or make_embedder(cfg)
    if store.manifest.get("embedding_model") not in (None, embedder.name):
        raise RuntimeError(
            f"Index was built with {store.manifest.get('embedding_model')} but the configured "
            f"embedder is {embedder.name}. Re-run ingest.py.")
    retriever = Retriever(store, embedder, cfg.retrieval)
    llm = llm or make_llm(cfg)
    graph = Workflow(cfg, store, retriever, llm).build()
    return Services(cfg=cfg, store=store, embedder=embedder, retriever=retriever, llm=llm, graph=graph)
