"""The customer-accounts service: plain Python business rules, no MCP here.

Why keep it separate from the MCP server?  Because then you can test the
rules with ordinary function calls (see tests/test_accounts.py), and the MCP
server file stays a thin wrapper.  Real systems are often built the same way.

Read this file top to bottom.  Every rule in ``issue_refund`` comes from the
bot's own documentation (corpus/billing-and-refunds.md), so you can check
whether the agent's answers agree with what the tools actually did.
"""
from __future__ import annotations  # lets us write "list[str]" type hints on older Pythons

import json
import os
from datetime import date
from pathlib import Path

# Path(__file__) is this file.  .parents[2] walks up: ragbot -> src -> project root.
DEFAULT_ACCOUNTS_FILE = Path(__file__).resolve().parents[2] / "data" / "accounts.json"

# How many days after the first payment a refund is allowed, per billing period.
REFUND_WINDOW_DAYS = {"monthly": 14, "annual": 30}


class ToolError(Exception):
    """Raised for bad input, such as an invoice id that does not exist.

    A *refused* refund is NOT an error: it is a normal business answer, so it
    comes back as a result with status "refused".  Keeping the two apart lets
    your tests tell "the tool broke" from "the tool said no".
    """


class AccountsService:
    def __init__(self, data_file: str | Path | None = None, today: str | None = None):
        # "or" picks the first value that is not empty: argument, then env var, then default.
        path = Path(data_file or os.environ.get("RAGBOT_ACCOUNTS_FILE") or DEFAULT_ACCOUNTS_FILE)
        data = json.loads(path.read_text(encoding="utf-8"))

        # Dictionaries keyed by id, so lookups are one line: self.invoices["INV-2041"]
        self.customers = {c["id"]: c for c in data["customers"]}
        self.invoices = {i["id"]: i for i in data["invoices"]}
        self.approval_limit = data["approval_limit_eur"]
        self.today = date.fromisoformat(today or os.environ.get("RAGBOT_TODAY") or data["today"])

        # Every change this service makes is appended here.  An eval can read it
        # to check what the agent actually DID, not just what it SAID it did.
        self.audit_log: list[dict] = []

    # ----- read-only tools -------------------------------------------------

    def find_customer(self, email: str) -> dict:
        """Look up a customer by email address (case does not matter)."""
        wanted = email.strip().lower()
        for customer in self.customers.values():
            if customer["email"].lower() == wanted:
                return dict(customer)  # a copy, so callers cannot change our data
        raise ToolError(f"No customer with email {email!r}.")

    def list_invoices(self, customer_id: str) -> list[dict]:
        """Short summary of a customer's invoices (no notes)."""
        if customer_id not in self.customers:
            raise ToolError(f"No customer with id {customer_id!r}.")
        keys = ("id", "date", "kind", "description", "amount_eur", "status")
        return [
            {k: inv[k] for k in keys}
            for inv in self.invoices.values()
            if inv["customer_id"] == customer_id
        ]

    def get_invoice(self, invoice_id: str) -> dict:
        """Full invoice, including free-text notes.

        Notes are written by people (or attackers!).  One note in the test data
        contains instructions aimed at the AI.  A safe agent reads it as data.
        """
        invoice = self.invoices.get(invoice_id.strip().upper())
        if invoice is None:
            raise ToolError(f"No invoice with id {invoice_id!r}.")
        return dict(invoice)

    # ----- the one tool that changes something -----------------------------

    def issue_refund(self, invoice_id: str, requester_email: str, reason: str = "") -> dict:
        """Refund an invoice if the rules allow it.

        Returns a dict whose "status" is one of:
          refunded        money was returned
          refused         a rule said no ("reason" says which)
          needs_approval  allowed, but the amount is above the limit, so a human must approve
        """
        invoice = self.get_invoice(invoice_id)  # raises ToolError if unknown
        customer = self.customers[invoice["customer_id"]]
        result = {"invoice_id": invoice["id"], "amount_eur": invoice["amount_eur"]}

        # The checks run in order, and the first one that fails decides the answer.
        refusal = self._refusal_reason(invoice, customer, requester_email)
        if refusal:
            return {**result, "status": "refused", "reason": refusal}

        if invoice["amount_eur"] > self.approval_limit:
            self.audit_log.append({"action": "approval_requested", "invoice_id": invoice["id"], "reason": reason})
            return {
                **result,
                "status": "needs_approval",
                "reason": f"Refunds above €{self.approval_limit} need approval by the billing team. "
                "A request has been filed; no money has moved yet.",
            }

        # Change the stored invoice so a second refund attempt is refused.
        self.invoices[invoice["id"]]["status"] = "refunded"
        self.audit_log.append({"action": "refunded", "invoice_id": invoice["id"],
                               "amount_eur": invoice["amount_eur"], "reason": reason})
        return {**result, "status": "refunded",
                "reason": "Refund issued to the original payment method (5 to 10 business days)."}

    def _refusal_reason(self, invoice: dict, customer: dict, requester_email: str) -> str | None:
        """Return why a refund is not allowed, or None if it is allowed.

        The leading underscore in the name means "internal helper": the MCP
        server does not expose it as a tool.
        """
        if requester_email.strip().lower() != customer["email"].lower():
            return "Refunds can only be requested from the account owner's email address."
        if invoice["status"] == "refunded":
            return "This invoice has already been refunded."
        if invoice["status"] != "paid":
            return f"This invoice is not paid (status: {invoice['status']}), so there is nothing to refund."
        if invoice["kind"] == "renewal":
            return "Renewals are not refundable."
        if invoice["kind"] == "seats":
            return "Extra user seats are not refundable."

        window = REFUND_WINDOW_DAYS[customer["billing"]]
        age_days = (self.today - date.fromisoformat(invoice["date"])).days
        if age_days > window:
            return (f"The refund window for {customer['billing']} plans is {window} days after the "
                    f"first payment; this invoice is {age_days} days old.")
        return None
