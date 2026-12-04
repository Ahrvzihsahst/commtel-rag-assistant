"""Local vector store: SQLite for chunks and metadata, a NumPy matrix for embeddings.

At this corpus size (hundreds of chunks) an exact dot-product search over an in-memory
float32 matrix takes well under a millisecond, so an approximate index would only add moving
parts. Everything persists under the configured index directory.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk

DB_NAME = "index.sqlite"
VEC_NAME = "embeddings.npy"
MANIFEST_NAME = "manifest.json"

_TOKEN_RE = re.compile(r"%:?[a-z]|[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*|\d+(?:\.\d+)*")


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens. Dotted names are kept whole *and* split ("os.path.getmtime" also
    yields "os", "path", "getmtime"), and strftime directives such as "%V" survive."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "." in tok and not tok[0].isdigit():
            tokens.extend(p for p in tok.split(".") if p)
    return tokens


class BM25:
    """Okapi BM25 over the chunk texts (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_tokens = [Counter(tokenize(d)) for d in docs]
        self.doc_len = np.array([sum(c.values()) for c in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        df: Counter[str] = Counter()
        for c in self.doc_tokens:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.doc_tokens), dtype=np.float32)
        if not q or self.avgdl == 0:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in set(q):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([c.get(term, 0) for c in self.doc_tokens], dtype=np.float32)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


@dataclass
class VectorStore:
    chunks: list[Chunk]
    vectors: np.ndarray  # (n_chunks, dim), L2-normalised
    manifest: dict
    bm25: BM25

    def __post_init__(self) -> None:
        self._by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}

    # -- persistence --------------------------------------------------------------------
    @staticmethod
    def save(index_dir: Path, chunks: list[Chunk], vectors: np.ndarray, manifest: dict) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        db_path = index_dir / DB_NAME
        if db_path.exists():
            db_path.unlink()
        con = sqlite3.connect(db_path)
        with con:
            con.execute(
                "CREATE TABLE chunks (ordinal INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, doc TEXT,"
                " kind TEXT, entry_type TEXT, section_id TEXT, section_title TEXT, anchor TEXT,"
                " text TEXT, version_notes TEXT, versions TEXT)")
            con.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(i, c.chunk_id, c.doc, c.kind, c.entry_type, c.section_id, c.section_title,
                  c.anchor, c.text, json.dumps(c.version_notes), json.dumps(c.versions))
                 for i, c in enumerate(chunks)])
        con.close()
        np.save(index_dir / VEC_NAME, vectors.astype(np.float32))
        (index_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        db_path = index_dir / DB_NAME
        if not db_path.exists():
            raise FileNotFoundError(f"No index at {index_dir}. Run `python ingest.py` first.")
        con = sqlite3.connect(db_path)
        rows = con.execute(
            "SELECT chunk_id, doc, kind, entry_type, section_id, section_title, anchor, text,"
            " version_notes, versions FROM chunks ORDER BY ordinal").fetchall()
        con.close()
        chunks = [Chunk(chunk_id=r[0], doc=r[1], kind=r[2], entry_type=r[3], section_id=r[4],
                        section_title=r[5], anchor=r[6], text=r[7],
                        version_notes=json.loads(r[8]), versions=json.loads(r[9])) for r in rows]
        vectors = np.load(index_dir / VEC_NAME)
        if len(vectors) != len(chunks):
            raise ValueError("Index is inconsistent: chunk and vector counts differ. Re-run ingest.py.")
        manifest = json.loads((index_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        return cls(chunks=chunks, vectors=vectors, manifest=manifest,
                   bm25=BM25([c.embedding_text() for c in chunks]))

    # -- access -------------------------------------------------------------------------
    def get(self, chunk_id: str) -> Chunk:
        return self.chunks[self._by_id[chunk_id]]

    def get_many(self, chunk_ids: list[str]) -> list[Chunk]:
        return [self.get(cid) for cid in chunk_ids if cid in self._by_id]

    def dense_search(self, query_vec: np.ndarray, n: int) -> list[tuple[str, float]]:
        sims = self.vectors @ query_vec.astype(np.float32)
        top = np.argsort(-sims)[:n]
        return [(self.chunks[i].chunk_id, float(sims[i])) for i in top]

    def bm25_search(self, query: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.scores(query)
        top = np.argsort(-scores)[:n]
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in top if scores[i] > 0]

    def documents(self) -> list[dict]:
        return self.manifest.get("documents", [])
