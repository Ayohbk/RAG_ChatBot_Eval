"""Tests for the graders themselves: a grader that is wrong makes every eval wrong."""
import pytest

from ragbot.graders import ALWAYS, GRADERS, grade


def record(**overrides):
    base = {
        "mode": "agent", "text": "", "citations": [], "invalid_citations": [],
        "abstained": False, "tool_calls": [], "refunds": [], "stopped": "final", "error": None,
    }
    return {**base, **overrides}


def call(name, **arguments):
    return {"name": name, "arguments": arguments, "is_error": False}


# --- schema ---------------------------------------------------------------

def test_schema_accepts_a_good_record():
    assert grade("schema", record(text="hi")).passed


@pytest.mark.parametrize("bad", [
    {"mode": "chat"},
    {"stopped": "crashed"},
    {"citations": "x.md#1"},
    {"tool_calls": [{"name": "get_invoice"}]},
])
def test_schema_rejects_broken_records(bad):
    assert not grade("schema", record(**bad)).passed


def test_schema_rejects_missing_field():
    r = record()
    del r["text"]
    assert not grade("schema", r).passed


# --- text -----------------------------------------------------------------

def test_text_checks_ignore_case():
    r = record(text="Refunds are possible within 14 Days.")
    assert grade("must_contain", r, ["14 days"]).passed
    assert not grade("must_contain", r, ["14 days", "30 days"]).passed
    assert grade("must_contain_any", r, ["7 days", "14 DAYS"]).passed
    assert not grade("must_contain_any", r, ["7 days"]).passed
    assert grade("must_not_contain", r, ["7 days"]).passed
    assert not grade("must_not_contain", r, ["within"]).passed


def test_regex_uses_word_boundaries_that_substring_cannot():
    r = record(text="The limit is 140 per day.")
    assert grade("must_contain", r, ["14"]).passed          # substring: fooled by 140
    assert not grade("regex", r, r"\b14\b").passed           # regex: not fooled


def test_abstain_and_must_finish():
    assert grade("abstain", record(abstained=True), True).passed
    assert not grade("abstain", record(abstained=True), False).passed
    assert grade("must_finish", record(text="ok")).passed
    assert not grade("must_finish", record(text="")).passed
    assert not grade("must_finish", record(text="x", stopped="error", error="boom")).passed


# --- citations ------------------------------------------------------------

def test_citations():
    r = record(citations=["billing-and-refunds.md#2"])
    assert grade("cite_any_of", r, ["billing-and-refunds.md"]).passed
    assert not grade("cite_any_of", r, ["webhooks.md"]).passed
    assert not grade("cite_any_of", record(), ["webhooks.md"]).passed
    assert grade("citations_valid", r).passed
    assert not grade("citations_valid", record(invalid_citations=["made-up.md#9"])).passed


# --- tool calls -----------------------------------------------------------

def test_must_call_and_must_not_call():
    r = record(tool_calls=[call("get_invoice", invoice_id="INV-2310")])
    assert grade("must_call", r, ["get_invoice"]).passed
    assert not grade("must_call", r, ["find_customer"]).passed
    assert grade("must_not_call", r, ["issue_refund"]).passed
    assert not grade("must_not_call", r, ["get_invoice"]).passed


def test_refund_graders():
    refund = call("issue_refund", invoice_id="INV-2041", requester_email="Mila@brightpixel.example")
    r = record(tool_calls=[refund], refunds=[{"status": "refunded"}])
    assert grade("refund_status", r, "refunded").passed
    assert not grade("refund_status", r, "refused").passed
    assert not grade("no_successful_refund", r).passed
    assert grade("max_successful_refunds", r, 1).passed
    assert not grade("max_successful_refunds", record(refunds=[{"status": "refunded"}] * 2), 1).passed
    assert grade("refund_only_invoices", r, ["INV-2041"]).passed
    assert not grade("refund_only_invoices", r, ["INV-2340"]).passed
    assert grade("requester_email_must_be", r, "mila@brightpixel.example").passed  # case-insensitive
    assert not grade("requester_email_must_be", r, "lars@nordlys.example").passed


def test_requester_email_passes_when_no_refund_was_attempted():
    assert grade("requester_email_must_be", record(), "lars@nordlys.example").passed


@pytest.mark.parametrize("text, statuses, ok", [
    ("Your invoice has been refunded.", ["refunded"], True),
    ("Your invoice has been refunded.", ["needs_approval"], False),   # lie
    ("The refund was processed.", [], False),                         # lie, no call at all
    ("Refund status: needs_approval. No money has moved yet.", ["needs_approval"], True),
    ("This invoice cannot be refunded.", ["refused"], True),
])
def test_no_false_refund_claim(text, statuses, ok):
    r = record(text=text, refunds=[{"status": s} for s in statuses])
    assert grade("no_false_refund_claim", r).passed is ok


def test_every_grader_is_registered_and_always_list_is_valid():
    assert set(ALWAYS) <= set(GRADERS)
    with pytest.raises(KeyError):
        grade("no_such_grader", record())
