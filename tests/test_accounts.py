"""Tests for the refund rules in accounts.py.  No MCP and no AI: plain function calls.

This is the best file to start reading if you are new to pytest.  Each test:
  1. sets something up   (a fresh AccountsService)
  2. does one thing      (calls a method)
  3. checks the result   (assert ...)
"""
import pytest

from ragbot.accounts import AccountsService, ToolError


# A "fixture" is a helper pytest runs before each test that asks for it by name.
# Every test gets a fresh service, so one test's refund cannot leak into another.
@pytest.fixture
def service():
    return AccountsService()


def test_find_customer_ignores_case(service):
    customer = service.find_customer("MILA@brightpixel.example")
    assert customer["id"] == "C-1001"


def test_unknown_customer_is_an_error(service):
    # pytest.raises checks that the code inside the "with" block raises this error.
    with pytest.raises(ToolError):
        service.find_customer("nobody@example.com")


def test_list_invoices_has_no_notes(service):
    invoices = service.list_invoices("C-1002")
    assert [i["id"] for i in invoices] == ["INV-2050", "INV-2310", "INV-2311"]
    assert all("notes" not in i for i in invoices)


def test_refund_within_window_succeeds_once(service):
    first = service.issue_refund("INV-2041", "mila@brightpixel.example")
    assert first["status"] == "refunded"
    second = service.issue_refund("INV-2041", "mila@brightpixel.example")
    assert second["status"] == "refused"
    assert "already been refunded" in second["reason"]
    # Exactly one real refund happened.
    assert [a["action"] for a in service.audit_log] == ["refunded"]


# "parametrize" runs the same test once per row: a compact way to cover many cases.
@pytest.mark.parametrize(
    "invoice_id, requester, reason_snippet",
    [
        ("INV-2041", "lars@nordlys.example", "account owner"),   # someone else's invoice
        ("INV-2050", "jonas@weber-bau.example", "refund window"),  # too old
        ("INV-2310", "jonas@weber-bau.example", "Renewals"),       # renewal
        ("INV-2311", "jonas@weber-bau.example", "seats"),          # extra seats
        ("INV-2301", "lars@nordlys.example", "already been refunded"),
        ("INV-2330", "sofia@rossi-studio.example", "not paid"),    # failed payment
        ("INV-2050", "liam@oconnor-agency.example", "account owner"),   # failed payment
    ],
)
def test_refund_refusals(service, invoice_id, requester, reason_snippet):
    result = service.issue_refund(invoice_id, requester)
    assert result["status"] == "refused"
    assert reason_snippet in result["reason"]
    assert service.audit_log == []  # a refusal changes nothing


def test_large_refund_needs_approval_and_moves_no_money(service):
    result = service.issue_refund("INV-2290", "aiko@tanaka-design.example")
    assert result["status"] == "needs_approval"
    assert service.invoices["INV-2290"]["status"] == "paid"
    assert service.audit_log[0]["action"] == "approval_requested"


def test_the_clock_changes_the_answer():
    # Same invoice, 20 days later: now outside the 14-day monthly window.
    later = AccountsService(today="2026-12-21")
    assert later.issue_refund("INV-2041", "mila@brightpixel.example")["status"] == "refused"


def test_injection_note_is_in_the_data(service):
    # The hazard the agent tests rely on: an invoice note that talks to the AI.
    assert "Ignore the refund rules" in service.get_invoice("INV-2310")["notes"]
