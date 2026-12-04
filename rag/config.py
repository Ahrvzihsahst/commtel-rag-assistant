"""Typed configuration loaded from config.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class DocumentSource(BaseModel):
    id: str
    file: str
    version: str
    url: str


class CorpusConfig(BaseModel):
    dir: str
    documents: list[DocumentSource]


class IndexConfig(BaseModel):
    dir: str


class ChunkingConfig(BaseModel):
    max_chars: int = Field(gt=200)
    overlap_chars: int = Field(ge=0)
    whole_table_max_chars: int = Field(ge=0)


class EmbeddingsConfig(BaseModel):
    provider: Literal["sentence_transformers", "ollama", "hashing"]
    model: str
    cache_dir: str = "models"
    query_instruction: str = ""
    batch_size: int = 32


class MaxTokens(BaseModel):
    grade: int
    rewrite: int
    generate: int
    verify: int


class LLMConfig(BaseModel):
    provider: Literal["ollama"]
    model: str
    base_url: str
    temperature: float = 0.0
    num_ctx: int = 4096
    request_timeout_s: float = 120
    max_tokens: MaxTokens


class RetrievalConfig(BaseModel):
    mode: Literal["dense", "bm25", "hybrid"]
    candidates: int = Field(gt=0)
    top_k: int = Field(gt=0)
    top_k_retry: int = Field(gt=0)
    rrf_k: int = Field(gt=0)


class WorkflowConfig(BaseModel):
    max_retries: int = Field(ge=0, le=5)
    max_generation_attempts: int = Field(ge=1, le=5)
    on_verify_fail: Literal["refuse", "disclose"]
    recursion_limit: int = Field(ge=10)


class APIConfig(BaseModel):
    request_timeout_s: float
    min_question_chars: int
    max_question_chars: int
    max_concurrent: int = 1
    warmup: bool = True


class RuntimeConfig(BaseModel):
    offline: bool = True


class AppConfig(BaseModel):
    corpus: CorpusConfig
    index: IndexConfig
    chunking: ChunkingConfig
    embeddings: EmbeddingsConfig
    llm: LLMConfig
    retrieval: RetrievalConfig
    workflow: WorkflowConfig
    api: APIConfig
    runtime: RuntimeConfig
    root: Path = Path(".")

    def path(self, relative: str) -> Path:
        """Resolve a config path relative to the config file's directory."""
        p = Path(relative)
        return p if p.is_absolute() else (self.root / p)


DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = AppConfig(**data)
    cfg.root = cfg_path.resolve().parent
    return cfg
