"""Runtime configuration for the RAG chatbot.

Every knob that changes answer quality lives here, so an evaluation can vary
one thing at a time and record exactly what was run.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
PROVIDERS = ("anthropic", "openai", "stub")


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


def _detect_provider() -> str:
    explicit = _env("RAGBOT_PROVIDER")
    if explicit:
        return explicit.lower()
    if _env("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _env("OPENAI_API_KEY"):
        return "openai"
    return "stub"


@dataclass(frozen=True)
class Config:
    provider: str = "stub"  # anthropic | openai | stub
    model: str | None = None  # anthropic has a default; openai needs one
    prompt_version: str = "v1"  # see ragbot.prompts.PROMPTS
    chunk_words: int = 120
    chunk_overlap: int = 20
    top_k: int = 4
    temperature: float | None = None  # None = the provider's default
    max_tokens: int = 600
    corpus_dir: str = str(DEFAULT_CORPUS_DIR)
    include_archived: bool = True  # False hides archived docs from retrieval

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}, got {self.provider!r}")
        if self.chunk_words < 1:
            raise ValueError("chunk_words must be at least 1")
        if not 0 <= self.chunk_overlap < self.chunk_words:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_words")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        if self.provider == "anthropic":
            return DEFAULT_ANTHROPIC_MODEL
        if self.provider == "openai":
            raise ValueError("Set RAGBOT_MODEL (or Config.model) when using the openai provider")
        return "stub"

    def replace(self, **changes) -> "Config":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_env(cls) -> "Config":
        defaults = cls()
        temperature = _env("RAGBOT_TEMPERATURE")
        include_archived = _env("RAGBOT_INCLUDE_ARCHIVED")
        return cls(
            provider=_detect_provider(),
            model=_env("RAGBOT_MODEL"),
            prompt_version=_env("RAGBOT_PROMPT") or defaults.prompt_version,
            chunk_words=int(_env("RAGBOT_CHUNK_WORDS") or defaults.chunk_words),
            chunk_overlap=int(_env("RAGBOT_CHUNK_OVERLAP") or defaults.chunk_overlap),
            top_k=int(_env("RAGBOT_TOP_K") or defaults.top_k),
            temperature=float(temperature) if temperature else None,
            max_tokens=int(_env("RAGBOT_MAX_TOKENS") or defaults.max_tokens),
            corpus_dir=_env("RAGBOT_CORPUS_DIR") or defaults.corpus_dir,
            include_archived=(include_archived or "true").lower() not in ("0", "false", "no"),
        )
