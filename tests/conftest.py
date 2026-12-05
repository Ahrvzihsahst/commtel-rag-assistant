"""Shared fixtures: a real index of the corpus built with the hashing embedder, and a
scripted fake LLM, so tests run in seconds with no model downloads and no Ollama."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag import prompts
from rag.chunking import chunk_html
from rag.config import load_config
from rag.embeddings import HashingEmbedder
from rag.store import VectorStore

ROOT = Path(__file__).resolve().parent.parent


def _first_passage_sentence(prompt: str) -> str:
    """The first line of passage P1's text, as a stand-in for a sentence the model would copy."""
    import re
    m = re.search(r"\[P1\] \(.*?\)\n(.+)", prompt)
    return m.group(1).strip() if m else ""


class FakeLLM:
    """Answers each prompt type from a script. Attributes choose the behaviour per test."""

    name = "fake"

    def __init__(self, grade="sufficient", generate="answer", verify=True, available=True, delay=0.0):
        self.grade_mode, self.generate_mode, self.verify_ok = grade, generate, verify
        self.available, self.delay = available, delay
        self.calls: list[str] = []

    def ping(self) -> None:
        from rag.llm import LLMUnavailable
        if not self.available:
            raise LLMUnavailable("fake model offline")

    def complete(self, system: str, prompt: str, *, max_tokens: int, json_mode: bool = False) -> str:
        import time
        if self.delay:
            time.sleep(self.delay)
        if system == prompts.GRADE_SYSTEM:
            self.calls.append("grade")
            if self.grade_mode == "garbage":
                return "I think maybe"
            if self.grade_mode == "insufficient":
                return json.dumps({"evidence": [], "answerable": False})
            if self.grade_mode == "fabricated":
                return json.dumps({"evidence": [{"passage": "P1", "quote": "this sentence is invented by the model and appears nowhere"}],
                                   "answerable": True})
            return json.dumps({"evidence": [{"passage": "P1", "quote": _first_passage_sentence(prompt)}],
                               "answerable": True})
        if system == prompts.REWRITE_SYSTEM:
            self.calls.append("rewrite")
            return "os.path getmtime modification time"
        if system == prompts.GENERATE_SYSTEM:
            self.calls.append("generate")
            if self.generate_mode == "decline":
                return prompts.NOT_COVERED
            if self.generate_mode == "no_citation":
                return "It returns a float."
            if self.generate_mode == "bad_label":
                return "It returns a float [P9]."
            return "It returns seconds since the epoch as a float [P1]."
        if system == prompts.VERIFY_SYSTEM:
            self.calls.append("verify")
            support = _first_passage_sentence(prompt) if self.verify_ok else None
            return json.dumps({"claims": [{"claim": "returns seconds since the epoch", "support": support}]})
        raise AssertionError("unexpected prompt")


@pytest.fixture(scope="session")
def test_cfg(tmp_path_factory):
    cfg = load_config(ROOT / "config.yaml")
    index_dir = tmp_path_factory.mktemp("index")
    cfg.index.dir = str(index_dir)
    cfg.embeddings.provider = "hashing"
    return cfg


@pytest.fixture(scope="session")
def built_index(test_cfg):
    emb = HashingEmbedder()
    chunks = []
    for src in test_cfg.corpus.documents:
        html = (test_cfg.path(test_cfg.corpus.dir) / src.file).read_text(encoding="utf-8")
        chunks += chunk_html(src.id, html, test_cfg.chunking)
    vecs = emb.embed_documents([c.embedding_text() for c in chunks])
    docs = [{"doc": s.id, "file": s.file, "version": s.version, "url": s.url,
             "chunk_count": sum(c.doc == s.id for c in chunks)} for s in test_cfg.corpus.documents]
    VectorStore.save(Path(test_cfg.index.dir), chunks, vecs,
                     {"ingested_at": "2026-12-04T00:00:00+00:00", "embedding_model": emb.name,
                      "documents": docs})
    return VectorStore.load(Path(test_cfg.index.dir))


@pytest.fixture
def make_services(test_cfg, built_index):
    from rag.service import load_services

    def _make(**llm_kwargs):
        return load_services(cfg=test_cfg, embedder=HashingEmbedder(), llm=FakeLLM(**llm_kwargs))
    return _make
