"""Embedding models behind one small interface; the provider is chosen in config.yaml."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from typing import Protocol

import numpy as np

from .config import AppConfig


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.clip(norms, 1e-12, None)).astype(np.float32)


class SentenceTransformerEmbedder:
    """Local sentence-transformers model (default: BAAI/bge-small-en-v1.5, 384 dims, CPU)."""

    def __init__(self, model: str, cache_dir: str, query_instruction: str, batch_size: int) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily

        self.name = model
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.model = SentenceTransformer(model, cache_folder=cache_dir, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 100).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_instruction + text],
                                 normalize_embeddings=True)[0].astype(np.float32)


class OllamaEmbedder:
    """Embeddings served by a local Ollama (e.g. nomic-embed-text)."""

    def __init__(self, model: str, base_url: str, query_instruction: str = "") -> None:
        self.name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.query_instruction = query_instruction

    def _embed(self, texts: list[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(f"{self.base_url}/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return _normalise(np.array(data["embeddings"], dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(texts[i:i + 32]) for i in range(0, len(texts), 32)])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_instruction + text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder. Used only by the tests (no model download)."""

    def __init__(self, dim: int = 512) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        from .store import tokenize

        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vec(text)[None, :])[0]


def make_embedder(cfg: AppConfig) -> Embedder:
    e = cfg.embeddings
    if cfg.runtime.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if e.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(e.model, str(cfg.path(e.cache_dir)),
                                           e.query_instruction, e.batch_size)
    if e.provider == "ollama":
        return OllamaEmbedder(e.model, cfg.llm.base_url, e.query_instruction)
    if e.provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embeddings provider: {e.provider}")
