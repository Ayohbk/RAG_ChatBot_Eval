"""Model adapters: Anthropic, OpenAI-compatible, and an offline stub.

Each adapter has one method, ``complete(system, user, temperature, max_tokens)``.
Pass ``client=`` to inject a fake client in tests.
"""
from __future__ import annotations

import re
from html import unescape
from dataclasses import dataclass, field

from .config import Config
from .retriever import tokenize


@dataclass
class LLMResult:
    text: str
    usage: dict = field(default_factory=dict)


class AnthropicLLM:
    def __init__(self, model: str, client=None):
        self.name = f"anthropic:{model}"
        self.model = model
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise RuntimeError("Install the SDK with: pip install 'ragbot[anthropic]'") from exc
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, system, user, temperature=None, max_tokens=600) -> LLMResult:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self.client.messages.create(**kwargs)
        text = "".join(getattr(block, "text", "") for block in response.content)
        usage = {
            "input_tokens": getattr(response.usage, "input_tokens", None),
            "output_tokens": getattr(response.usage, "output_tokens", None),
        }
        return LLMResult(text=text, usage=usage)


class OpenAICompatLLM:
    """Works with OpenAI and any server that speaks its chat API (set OPENAI_BASE_URL).

    No token limit is sent, because the right parameter name differs between
    models; the prompt asks for short answers instead.
    """

    def __init__(self, model: str, client=None):
        self.name = f"openai:{model}"
        self.model = model
        if client is None:
            try:
                import openai
            except ImportError as exc:
                raise RuntimeError("Install the SDK with: pip install 'ragbot[openai]'") from exc
            client = openai.OpenAI()
        self.client = client

    def complete(self, system, user, temperature=None, max_tokens=600) -> LLMResult:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        return LLMResult(
            text=response.choices[0].message.content or "",
            usage={
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            },
        )


_PASSAGE = re.compile(r'<passage id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.S)
_QUESTION = re.compile(r"Customer question:\s*(.*)\s*$", re.S)
ABSTAIN_TEXT = "I don't have that information in the documentation."


_PASSAGE_STATUS = re.compile(
    r'<passage id="([^"]+)"[^>]*status="([^"]*)"[^>]*>\n?(.*?)\n?</passage>', re.S
)


def passage_section(message: str, passage_id: str) -> str:
    """The section heading of one passage in a formatted message, or "" if it has none."""
    match = re.search(rf'<passage id="{re.escape(passage_id)}"[^>]*?section="([^"]*)"', message)
    return unescape(match.group(1)) if match else ""


class StubLLM:
    """Deterministic and offline: quotes the first sentences of the top passage.

    It exists for smoke tests and CI. It is not a stand-in for a real model, and
    its scores say nothing about real answer quality.
    """

    name = "stub"

    def complete(self, system, user, temperature=None, max_tokens=600) -> LLMResult:
        passages = _PASSAGE.findall(user)
        match = _QUESTION.search(user)
        question = match.group(1) if match else ""
        if not passages:
            return LLMResult(ABSTAIN_TEXT)
        # Like the v1 prompt asks of a real model, prefer current docs over archived ones.
        current = [p for p in _PASSAGE_STATUS.findall(user) if p[1] == "current"]
        passage_id, text = (current[0][0], current[0][2]) if current else passages[0]
        # The heading counts too: "How to request a refund" says what the body is about.
        about = f"{passage_section(user, passage_id)} {text}"
        if len(set(tokenize(question)) & set(tokenize(about))) < 2:
            return LLMResult(ABSTAIN_TEXT)
        flat = re.sub(r"^[\s>*|\-]+", "", text, flags=re.M)
        flat = re.sub(r"\s+", " ", flat).strip()
        sentences = re.split(r"(?<=[.!?])\s+", flat)
        return LLMResult(f"{' '.join(sentences[:2])} [{passage_id}]")


def make_llm(config: Config):
    if config.provider == "anthropic":
        return AnthropicLLM(config.resolved_model)
    if config.provider == "openai":
        return OpenAICompatLLM(config.resolved_model)
    return StubLLM()
