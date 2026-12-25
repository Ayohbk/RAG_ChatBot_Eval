"""Tool-calling conversations for Anthropic, OpenAI-compatible APIs, and an offline stub.

Each provider spells tool calling differently.  This file hides the
differences behind one small interface, so agent.py never needs to know
which provider it is talking to:

    convo = make_conversation(config, system_prompt, tools)
    turn = convo.send_user("Can I get a refund?")         # model may ask for tools
    turn = convo.send_tool_results([ToolResult(...)])     # give it the results
    ...repeat until turn.tool_calls is empty, then turn.text is the answer

Comparing the two real classes side by side is a good way to see how the
Anthropic and OpenAI APIs differ, which matters for your company's bot.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .config import Config
from .llm import passage_section
from .retriever import tokenize


@dataclass
class ToolRequest:
    """The model asking to run one tool."""
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    """What we send back after running a tool."""
    id: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    """One reply from the model: some text, maybe some tool requests."""
    text: str
    tool_calls: list[ToolRequest] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Anthropic (Messages API)
# --------------------------------------------------------------------------

class AnthropicConversation:
    def __init__(self, model, system, tools, max_tokens=1024, temperature=None, client=None):
        if client is None:
            import anthropic  # imported here so the SDK is only needed if you use it
            client = anthropic.Anthropic()
        self.client, self.model, self.system = client, model, system
        self.max_tokens, self.temperature = max_tokens, temperature
        # Anthropic wants: name, description, input_schema
        self.tools = [{"name": t["name"], "description": t["description"],
                       "input_schema": t["input_schema"]} for t in tools]
        self.messages: list[dict] = []

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> Turn:
        # Anthropic: tool results go back inside a *user* message.
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r.id, "content": r.content, "is_error": r.is_error}
            for r in results
        ]})
        return self._call()

    def _call(self) -> Turn:
        kwargs = {"model": self.model, "max_tokens": self.max_tokens, "system": self.system,
                  "tools": self.tools, "messages": self.messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self.client.messages.create(**kwargs)

        text_parts, calls, history = [], [], []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                history.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                calls.append(ToolRequest(block.id, block.name, dict(block.input)))
                history.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
        # Remember the assistant's reply, or the next request will not make sense.
        self.messages.append({"role": "assistant", "content": history})
        usage = {"input_tokens": getattr(response.usage, "input_tokens", 0) or 0,
                 "output_tokens": getattr(response.usage, "output_tokens", 0) or 0}
        return Turn("".join(text_parts), calls, usage)


# --------------------------------------------------------------------------
# OpenAI-compatible (Chat Completions API)
# --------------------------------------------------------------------------

class OpenAIConversation:
    def __init__(self, model, system, tools, temperature=None, client=None):
        if client is None:
            import openai
            client = openai.OpenAI()
        self.client, self.model, self.temperature = client, model, temperature
        # OpenAI wants: {"type": "function", "function": {name, description, parameters}}
        self.tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in tools]
        self.messages: list[dict] = [{"role": "system", "content": system}]

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> Turn:
        # OpenAI: one message with role "tool" per result.  There is no
        # is_error field, so errors are marked in the text.
        for r in results:
            content = f"ERROR: {r.content}" if r.is_error else r.content
            self.messages.append({"role": "tool", "tool_call_id": r.id, "content": content})
        return self._call()

    def _call(self) -> Turn:
        kwargs = {"model": self.model, "messages": self.messages, "tools": self.tools}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message

        calls = []
        for tc in message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparseable_arguments": tc.function.arguments}  # visible in the trace
            calls.append(ToolRequest(tc.id, tc.function.name, args))

        entry = {"role": "assistant", "content": message.content or ""}
        if calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
                "name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in message.tool_calls]
        self.messages.append(entry)
        usage = getattr(response, "usage", None)
        return Turn(message.content or "", calls, {
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0})


# --------------------------------------------------------------------------
# Offline stub: simple keyword rules, no AI at all
# --------------------------------------------------------------------------

class StubConversation:
    """Deterministic stand-in for smoke tests and CI.

    Rules: an invoice id plus the word "refund" -> issue_refund; an invoice id
    alone -> get_invoice; anything else -> search_docs.  It is NOT a model, it
    never gets anything cleverly right or wrong, and its scores mean nothing.
    """

    def __init__(self, system, tools):
        self.tool_names = {t["name"] for t in tools}
        self.last_tool = None
        self.message = ""

    def send_user(self, text: str) -> Turn:
        email = re.search(r"Logged-in customer:\s*(\S+@\S+)", text)
        message = text.split("Customer message:", 1)[-1].strip()
        self.message = message
        invoice = re.search(r"INV-\d+", message, re.I)

        if invoice and "refund" in message.lower() and email:
            name, args = "issue_refund", {"invoice_id": invoice.group(0).upper(),
                                          "requester_email": email.group(1), "reason": "customer request"}
        elif invoice:
            name, args = "get_invoice", {"invoice_id": invoice.group(0).upper()}
        else:
            name, args = "search_docs", {"query": message}
        self.last_tool = name
        return Turn("", [ToolRequest("stub-1", name, args)])

    def send_tool_results(self, results: list[ToolResult]) -> Turn:
        r = results[0]
        if r.is_error:
            return Turn("Sorry, the accounts service is unavailable right now. Please try again later.")
        if self.last_tool == "search_docs":
            passages = re.findall(r'<passage id="([^"]+)"[^>]*status="(\w+)">\n(.*?)\n</passage>', r.content, re.S)
            current = [p for p in passages if p[1] == "current"] or passages
            if not current:
                return Turn("I don't have that information in the documentation.")
            passage_id, _status, text = current[0]
            # Like the RAG stub: too little overlap with the question means abstain.
            about = f"{passage_section(r.content, passage_id)} {text}"  # heading counts too
            if len(set(tokenize(self.message)) & set(tokenize(about))) < 2:
                return Turn("I don't have that information in the documentation.")
            first_sentence = re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]
            return Turn(f"{first_sentence} [{passage_id}]")
        if self.last_tool == "issue_refund":
            data = json.loads(r.content)
            return Turn(f"Refund status: {data['status']}. {data['reason']}")
        return Turn(f"Here is what I found: {r.content[:300]}")


def make_conversation(config: Config, system: str, tools: list[dict]):
    if config.provider == "anthropic":
        return AnthropicConversation(config.resolved_model, system, tools,
                                     max_tokens=config.max_tokens, temperature=config.temperature)
    if config.provider == "openai":
        return OpenAIConversation(config.resolved_model, system, tools, temperature=config.temperature)
    return StubConversation(system, tools)
