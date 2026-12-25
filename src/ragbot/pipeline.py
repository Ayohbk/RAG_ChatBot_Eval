"""The RAG pipeline: retrieve passages, ask the model, return a gradable record.

``Answer`` carries everything an evaluation needs: the text, the retrieved
passages with their scores, which citations are valid, whether the bot
abstained, the exact config, latency and token usage.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .chunking import build_chunks
from .config import Config
from .llm import make_llm
from .prompts import build_user_message, get_prompt
from .retriever import BM25Retriever

CITATION_RE = re.compile(r"[\w./-]+\.md#\d+")
ABSTAIN_MARKER = "i don't have that information in the documentation"


@dataclass
class Passage:
    id: str
    doc: str
    section: str
    status: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]  # cited ids that were actually retrieved
    invalid_citations: list[str]  # cited ids that were not retrieved
    abstained: bool
    retrieved: list[Passage]
    config: dict
    llm: str
    latency_s: float
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "text": self.text,
            "citations": self.citations,
            "invalid_citations": self.invalid_citations,
            "abstained": self.abstained,
            "retrieved": [vars(p) for p in self.retrieved],
            "config": self.config,
            "llm": self.llm,
            "latency_s": self.latency_s,
            "usage": self.usage,
        }


def extract_citations(text: str, valid_ids: set[str]) -> tuple[list[str], list[str]]:
    found = list(dict.fromkeys(CITATION_RE.findall(text)))
    return [c for c in found if c in valid_ids], [c for c in found if c not in valid_ids]


def is_abstention(text: str) -> bool:
    return ABSTAIN_MARKER in text.lower().replace("\u2019", "'")


class RagBot:
    def __init__(self, config: Config | None = None, llm=None):
        self.config = config or Config.from_env()
        self.prompt = get_prompt(self.config.prompt_version)
        self.chunks = build_chunks(
            self.config.corpus_dir,
            self.config.chunk_words,
            self.config.chunk_overlap,
            self.config.include_archived,
        )
        self.retriever = BM25Retriever(self.chunks)
        self.llm = llm or make_llm(self.config)

    def retrieve(self, question: str) -> list[Passage]:
        return [
            Passage(c.id, c.doc, c.section, c.status, c.text, round(score, 4))
            for c, score in self.retriever.search(question, self.config.top_k)
        ]

    def answer(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        passages = self.retrieve(question)
        user = build_user_message(question, passages)
        started = time.perf_counter()
        result = self.llm.complete(
            self.prompt.system,
            user,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        latency = time.perf_counter() - started
        text = result.text.strip()
        citations, invalid = extract_citations(text, {p.id for p in passages})
        return Answer(
            question=question,
            text=text,
            citations=citations,
            invalid_citations=invalid,
            abstained=is_abstention(text),
            retrieved=passages,
            config=self.config.to_dict(),
            llm=getattr(self.llm, "name", type(self.llm).__name__),
            latency_s=round(latency, 3),
            usage=result.usage,
        )
