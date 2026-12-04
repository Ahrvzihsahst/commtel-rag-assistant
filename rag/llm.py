"""LLM access behind a small interface. The committed default is a local Ollama model."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Protocol

from .config import AppConfig


class LLMError(RuntimeError):
    """The model returned an error or an unusable response."""


class LLMUnavailable(LLMError):
    """The model server cannot be reached or the model is not installed."""


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, prompt: str, *, max_tokens: int, json_mode: bool = False) -> str: ...

    def ping(self) -> None: ...


class OllamaClient:
    def __init__(self, model: str, base_url: str, temperature: float, num_ctx: int,
                 timeout_s: float) -> None:
        self.name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        req = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            if exc.code == 404:
                raise LLMUnavailable(f"Model '{self.model}' not found in Ollama: {detail}") from exc
            raise LLMError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            raise LLMUnavailable(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc
        except TimeoutError as exc:
            raise LLMError(f"Ollama did not answer within {timeout}s") from exc

    def complete(self, system: str, prompt: str, *, max_tokens: int, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx,
                        "num_predict": max_tokens, "seed": 0},
        }
        if json_mode:
            payload["format"] = "json"
        data = self._post("/api/chat", payload, self.timeout_s)
        return (data.get("message") or {}).get("content", "").strip()

    def ping(self) -> None:
        req = urllib.request.Request(f"{self.base_url}/api/tags")
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                tags = json.loads(resp.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            raise LLMUnavailable(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc
        names = {m.get("name", "") for m in tags.get("models", [])}
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names:
            raise LLMUnavailable(f"Model '{self.model}' is not pulled. Run: ollama pull {self.model}")


def make_llm(cfg: AppConfig) -> LLMClient:
    c = cfg.llm
    if c.provider == "ollama":
        return OllamaClient(c.model, c.base_url, c.temperature, c.num_ctx, c.request_timeout_s)
    raise ValueError(f"Unknown LLM provider: {c.provider}")


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating stray text around it."""
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}
