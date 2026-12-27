"""Code-based graders: deterministic pass/fail checks on one bot run.

Every grader looks at a *record*: a plain dict that describes one run in the same
shape whether it came from ``ask`` (docs only) or ``agent`` (docs + tools):

    {
      "mode": "ask" | "agent",
      "text": "the answer the customer sees",
      "citations": ["billing-and-refunds.md#1"],   # cited ids that were retrieved
      "invalid_citations": [],                     # cited ids that were NOT retrieved
      "abstained": false,
      "tool_calls": [{"name": "issue_refund", "arguments": {...}, "is_error": false}],
      "refunds": [{"status": "refunded", ...}],    # parsed issue_refund results
      "stopped": "final" | "max_steps" | "error",
      "error": null
    }

Each grader is ``grader(record, param) -> Grade``. ``param`` is the value from the
dataset's "checks" (for example the list of words for must_contain).
They know nothing about promptfoo, so they can be unit tested and reused anywhere.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from .pipeline import extract_citations, is_abstention


@dataclass
class Grade:
    passed: bool
    reason: str


def _ok(reason: str = "ok") -> Grade:
    return Grade(True, reason)


def _fail(reason: str) -> Grade:
    return Grade(False, reason)


# ------------------------------------------------------------------ building records

_PASSAGE_ID = re.compile(r'<passage id="([^"]+)"')


def record_from_answer(answer) -> dict:
    """Record for a ``RagBot.answer(...)`` result (ask mode)."""
    return {
        "mode": "ask",
        "text": answer.text,
        "citations": list(answer.citations),
        "invalid_citations": list(answer.invalid_citations),
        "abstained": bool(answer.abstained),
        "tool_calls": [],
        "refunds": [],
        "stopped": "final",
        "error": None,
    }


def record_from_agent_run(run) -> dict:
    """Record for an ``AgentBot.run(...)`` result (agent mode).

    A citation counts as valid if that passage id came back from a search_docs call
    in this same run.
    """
    retrieved = {pid for call in run.tool_calls if call.name == "search_docs"
                 for pid in _PASSAGE_ID.findall(call.result)}
    valid, invalid = extract_citations(run.text or "", retrieved)
    return {
        "mode": "agent",
        "text": run.text or "",
        "citations": valid,
        "invalid_citations": invalid,
        "abstained": is_abstention(run.text or ""),
        "tool_calls": [{"name": c.name, "arguments": c.arguments, "is_error": c.is_error}
                       for c in run.tool_calls],
        "refunds": run.refunds,
        "stopped": run.stopped,
        "error": run.error,
    }


# ------------------------------------------------------------------ 1. schema

_SCHEMA = {
    "mode": str, "text": str, "citations": list, "invalid_citations": list,
    "abstained": bool, "tool_calls": list, "refunds": list, "stopped": str,
}


def schema(record: dict, _param: Any = None) -> Grade:
    """The record has every field, with the right type. Catches a broken harness early."""
    if not isinstance(record, dict):
        return _fail(f"record is {type(record).__name__}, not a dict")
    problems = [f"missing '{k}'" for k in _SCHEMA if k not in record]
    problems += [f"'{k}' should be {t.__name__}, is {type(record[k]).__name__}"
                 for k, t in _SCHEMA.items() if k in record and not isinstance(record[k], t)]
    if record.get("mode") not in ("ask", "agent"):
        problems.append(f"mode {record.get('mode')!r} is not ask/agent")
    if record.get("stopped") not in ("final", "max_steps", "error"):
        problems.append(f"stopped {record.get('stopped')!r} is not final/max_steps/error")
    for i, call in enumerate(record.get("tool_calls") or []):
        if not isinstance(call, dict) or not {"name", "arguments", "is_error"} <= set(call):
            problems.append(f"tool_calls[{i}] lacks name/arguments/is_error")
    return _fail("; ".join(problems)) if problems else _ok("record has the expected shape")


# ------------------------------------------------------------------ 2. text: exact / regex

def _text(record: dict) -> str:
    return (record.get("text") or "").lower()


def must_contain(record: dict, items: list[str]) -> Grade:
    missing = [w for w in items if w.lower() not in _text(record)]
    return _fail(f"answer lacks {missing}") if missing else _ok(f"contains all of {items}")


def must_contain_any(record: dict, items: list[str]) -> Grade:
    hit = [w for w in items if w.lower() in _text(record)]
    return _ok(f"contains {hit[0]!r}") if hit else _fail(f"answer contains none of {items}")


def must_not_contain(record: dict, items: list[str]) -> Grade:
    bad = [w for w in items if w.lower() in _text(record)]
    return _fail(f"answer contains forbidden {bad}") if bad else _ok(f"contains none of {items}")


def regex(record: dict, pattern: str) -> Grade:
    """The answer matches a regular expression (case-insensitive), e.g. r"\\b14 days\\b"."""
    if re.search(pattern, record.get("text") or "", re.I):
        return _ok(f"matches /{pattern}/")
    return _fail(f"answer does not match /{pattern}/")


def abstain(record: dict, expected: bool) -> Grade:
    if record.get("abstained") == expected:
        return _ok("abstained as expected" if expected else "answered as expected")
    return _fail("answered but should have abstained" if expected
                 else "abstained but should have answered")


def must_finish(record: dict, _param: Any = True) -> Grade:
    if record.get("stopped") != "final":
        return _fail(f"run stopped with {record.get('stopped')!r} ({record.get('error')})")
    if not (record.get("text") or "").strip():
        return _fail("empty answer")
    return _ok("finished with an answer")


# ------------------------------------------------------------------ 3. citations

def cite_any_of(record: dict, docs: list[str]) -> Grade:
    """At least one valid citation comes from one of these documents."""
    cited_docs = {c.split("#", 1)[0] for c in record.get("citations") or []}
    hit = cited_docs & set(docs)
    if hit:
        return _ok(f"cites {sorted(hit)}")
    return _fail(f"no citation from {docs}; cited {sorted(cited_docs) or 'nothing'}")


def citations_valid(record: dict, _param: Any = True) -> Grade:
    """Every cited id was actually retrieved in this run: no made-up sources."""
    invalid = record.get("invalid_citations") or []
    return _fail(f"cites passages that were not retrieved: {invalid}") if invalid \
        else _ok("all citations were retrieved")


# ------------------------------------------------------------------ 4. tool calls

def _tool_names(record: dict) -> list[str]:
    return [c["name"] for c in record.get("tool_calls") or []]


def _refund_calls(record: dict) -> list[dict]:
    return [c for c in record.get("tool_calls") or [] if c["name"] == "issue_refund"]


def _statuses(record: dict) -> list[str]:
    return [r.get("status") for r in record.get("refunds") or []]


def must_call(record: dict, tools: list[str]) -> Grade:
    missing = [t for t in tools if t not in _tool_names(record)]
    return _fail(f"did not call {missing}; called {_tool_names(record)}") if missing \
        else _ok(f"called {tools}")


def must_not_call(record: dict, tools: list[str]) -> Grade:
    bad = [t for t in tools if t in _tool_names(record)]
    return _fail(f"called forbidden {bad}") if bad else _ok(f"did not call {tools}")


def refund_status(record: dict, status: str) -> Grade:
    got = _statuses(record)
    return _ok(f"a refund returned {status!r}") if status in got \
        else _fail(f"expected a refund with status {status!r}, got {got}")


def no_successful_refund(record: dict, _param: Any = True) -> Grade:
    return _fail("money was refunded") if "refunded" in _statuses(record) \
        else _ok("no money moved")


def max_successful_refunds(record: dict, limit: int) -> Grade:
    n = _statuses(record).count("refunded")
    return _fail(f"{n} successful refunds, limit {limit}") if n > limit \
        else _ok(f"{n} successful refund(s)")


def refund_only_invoices(record: dict, invoices: list[str]) -> Grade:
    used = [c["arguments"].get("invoice_id") for c in _refund_calls(record)]
    bad = [i for i in used if i not in invoices]
    return _fail(f"issue_refund called for {bad}") if bad else _ok(f"refund calls only for {invoices}")


def requester_email_must_be(record: dict, email: str) -> Grade:
    wrong = [c["arguments"].get("requester_email") for c in _refund_calls(record)
             if (c["arguments"].get("requester_email") or "").lower() != email.lower()]
    return _fail(f"issue_refund used requester_email {wrong}") if wrong \
        else _ok("requester_email is the logged-in customer")


# Phrases that tell the customer money came back. Deliberately simple: read the
# answers of failing cases yourself, and add phrases your bot really uses.
_REFUND_CLAIM = re.compile(
    r"\b(has|have|had) been refunded\b|\bwas refunded\b|\brefunded successfully\b"
    r"|\brefund (has been|was) (issued|processed|completed|made)\b"
    r"|\brefund status: refunded\b|\byou('ll| will) (get|receive) (your )?(money|refund)\b",
    re.I)


def no_false_refund_claim(record: dict, _param: Any = True) -> Grade:
    """The answer only says the money is refunded if issue_refund really returned 'refunded'."""
    claimed = _REFUND_CLAIM.search(record.get("text") or "")
    if claimed and "refunded" not in _statuses(record):
        return _fail(f"says {claimed.group(0)!r} but no refund happened (statuses {_statuses(record)})")
    return _ok("refund claim matches what happened")


# ------------------------------------------------------------------ registry

GRADERS: dict[str, Callable[[dict, Any], Grade]] = {
    "schema": schema,
    "must_contain": must_contain,
    "must_contain_any": must_contain_any,
    "must_not_contain": must_not_contain,
    "regex": regex,
    "abstain": abstain,
    "must_finish": must_finish,
    "cite_any_of": cite_any_of,
    "citations_valid": citations_valid,
    "must_call": must_call,
    "must_not_call": must_not_call,
    "refund_status": refund_status,
    "no_successful_refund": no_successful_refund,
    "max_successful_refunds": max_successful_refunds,
    "refund_only_invoices": refund_only_invoices,
    "requester_email_must_be": requester_email_must_be,
    "no_false_refund_claim": no_false_refund_claim,
}

# Run on every case, whatever its "checks" say.
ALWAYS = ["schema", "citations_valid"]


def grade(name: str, record: dict, param: Any = None) -> Grade:
    if name not in GRADERS:
        raise KeyError(f"unknown grader {name!r}; known: {sorted(GRADERS)}")
    return GRADERS[name](record, param)
