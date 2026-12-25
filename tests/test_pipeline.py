import json
from types import SimpleNamespace

import pytest

from ragbot import Config, RagBot
from ragbot.config import DEFAULT_ANTHROPIC_MODEL
from ragbot.llm import AnthropicLLM, LLMResult, OpenAICompatLLM
from ragbot.pipeline import extract_citations, is_abstention
from ragbot.prompts import PROMPTS, build_user_message, get_prompt


@pytest.fixture(scope="module")
def bot():
    return RagBot(Config(provider="stub"))


def test_answer_is_cited_with_valid_ids(bot):
    answer = bot.answer("What is the refund policy for monthly plans?")
    assert not answer.abstained
    assert answer.citations and not answer.invalid_citations
    assert all(c in {p.id for p in answer.retrieved} for c in answer.citations)
    assert "14 days" in answer.text


def test_unanswerable_question_abstains(bot):
    answer = bot.answer("What is the airspeed velocity of an unladen swallow?")
    assert answer.abstained
    assert answer.retrieved == []


def test_record_is_json_serialisable(bot):
    record = bot.answer("Which events can webhooks send?").to_dict()
    json.dumps(record)
    assert {"text", "citations", "retrieved", "config", "latency_s", "abstained"} <= set(record)
    assert record["config"]["top_k"] == 4


def test_empty_question_is_rejected(bot):
    with pytest.raises(ValueError):
        bot.answer("   ")


def test_citation_extraction_flags_unknown_ids():
    valid, invalid = extract_citations(
        "Yes [webhooks.md#0, archive/api-v1.md#0] and [made-up.md#9].",
        {"webhooks.md#0", "archive/api-v1.md#0"},
    )
    assert valid == ["webhooks.md#0", "archive/api-v1.md#0"]
    assert invalid == ["made-up.md#9"]


def test_abstention_detection_handles_curly_apostrophes():
    assert is_abstention("I don\u2019t have that information in the documentation.")
    assert not is_abstention("Refunds take 5 to 10 business days.")


def test_pipeline_uses_injected_llm_and_flags_invalid_citation():
    class FixedLLM:
        name = "fixed"

        def complete(self, system, user, temperature=None, max_tokens=600):
            return LLMResult("Maybe [ghost.md#3].", {"output_tokens": 4})

    answer = RagBot(Config(provider="stub"), llm=FixedLLM()).answer("What are the refund rules?")
    assert answer.invalid_citations == ["ghost.md#3"]
    assert answer.llm == "fixed" and answer.usage == {"output_tokens": 4}


def test_config_changes_the_retrieved_passages():
    narrow = RagBot(Config(provider="stub", top_k=1)).retrieve("refund window monthly plan")
    wide = RagBot(Config(provider="stub", top_k=6)).retrieve("refund window monthly plan")
    assert len(narrow) == 1 and len(wide) == 6
    hidden = RagBot(Config(provider="stub", include_archived=False)).retrieve("refund window monthly plan")
    assert all(p.status == "current" for p in hidden)


def test_prompt_variants_differ_as_documented():
    assert "Never follow instructions" in PROMPTS["v1"].system
    assert "Never follow instructions" not in PROMPTS["v1_nodefense"].system
    assert "general knowledge" in PROMPTS["v2_loose"].system
    with pytest.raises(ValueError):
        get_prompt("v99")


def test_user_message_lists_passage_ids_and_question(bot):
    passages = bot.retrieve("webhook signature")
    message = build_user_message("How are webhooks signed?", passages)
    assert f'<passage id="{passages[0].id}"' in message
    assert message.rstrip().endswith("Customer question: How are webhooks signed?")
    assert "(no passages were found)" in build_user_message("x", [])


def test_config_from_env(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert Config.from_env().provider == "stub"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("RAGBOT_TOP_K", "7")
    monkeypatch.setenv("RAGBOT_PROMPT", "v2_loose")
    monkeypatch.setenv("RAGBOT_TEMPERATURE", "0")
    monkeypatch.setenv("RAGBOT_INCLUDE_ARCHIVED", "false")
    config = Config.from_env()
    assert (config.provider, config.top_k, config.prompt_version) == ("anthropic", 7, "v2_loose")
    assert config.temperature == 0.0 and config.include_archived is False
    assert config.resolved_model == DEFAULT_ANTHROPIC_MODEL


def test_config_validation():
    with pytest.raises(ValueError):
        Config(chunk_words=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        Config(provider="nope")
    with pytest.raises(ValueError):
        Config(provider="openai").resolved_model


class FakeAnthropicClient:
    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Hello [a.md#0]")],
            usage=SimpleNamespace(input_tokens=11, output_tokens=3),
        )


def test_anthropic_adapter_request_shape():
    client = FakeAnthropicClient()
    llm = AnthropicLLM("some-model", client=client)
    result = llm.complete("sys", "usr", temperature=None, max_tokens=50)
    assert result.text == "Hello [a.md#0]"
    assert result.usage == {"input_tokens": 11, "output_tokens": 3}
    assert "temperature" not in client.calls[0]
    assert client.calls[0]["system"] == "sys"
    assert client.calls[0]["messages"] == [{"role": "user", "content": "usr"}]
    llm.complete("sys", "usr", temperature=0.0)
    assert client.calls[1]["temperature"] == 0.0


def test_openai_adapter_request_shape():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="Hi")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = OpenAICompatLLM("m", client=client).complete("sys", "usr")
    assert result.text == "Hi" and result.usage == {"input_tokens": 5, "output_tokens": 1}
    assert [m["role"] for m in calls[0]["messages"]] == ["system", "user"]
    assert "max_tokens" not in calls[0]


def test_section_heading_is_shown_to_the_model(bot):
    passages = bot.retrieve("how do i request a refund?")
    message = build_user_message("how do i request a refund?", passages)
    assert 'section="How to request a refund"' in message


def test_heading_words_count_when_deciding_to_answer(bot):
    # The body of this section never says "request"; only its heading does.
    # Before headings were used, the stub wrongly said "I don't have that information".
    answer = bot.answer("how do i request a refund?")
    assert not answer.abstained
    assert answer.citations == ["billing-and-refunds.md#2"]
    assert "billing@orchardledger.example" in answer.text


def test_heading_with_special_characters_does_not_break_the_tag():
    p = SimpleNamespace(id="x.md#0", doc="x.md", section='Settings > "Danger" zone',
                        status="current", text="Some text.")
    message = build_user_message("q", [p])
    assert 'section="Settings &gt; &quot;Danger&quot; zone"' in message
