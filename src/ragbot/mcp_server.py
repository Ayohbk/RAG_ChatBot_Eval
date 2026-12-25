"""MCP server that exposes the accounts service as tools.

Run it on its own with:   python -m ragbot.mcp_server
(It then waits silently for an MCP client on stdin/stdout.  The agent in
agent.py starts it for you, so you rarely need to run it by hand.)

What MCP adds on top of accounts.py: a standard way for any AI client (your
company's chatbot, Claude Desktop, this project's agent) to discover the tools,
read their descriptions and input schemas, and call them.  The descriptions
below are what the model reads when it decides which tool to use, so they are
part of the system under test too.

Fault injection (for testing how the agent copes when a service misbehaves):
    RAGBOT_MCP_FAULT=none    normal (default)
    RAGBOT_MCP_FAULT=slow    every call waits RAGBOT_MCP_SLOW_SECONDS (default 5) first
    RAGBOT_MCP_FAULT=error   every call fails with an error
    RAGBOT_MCP_FAULT=flaky   every second call fails
    RAGBOT_MCP_FAULT=down    the server exits immediately, as if the service were offline
"""
from __future__ import annotations

import os
import sys
import time

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .accounts import AccountsService

FAULT = os.environ.get("RAGBOT_MCP_FAULT", "none").lower()
SLOW_SECONDS = float(os.environ.get("RAGBOT_MCP_SLOW_SECONDS", "5"))

server = FastMCP("orchard-accounts", log_level="WARNING")
service = AccountsService()
_calls = {"count": 0}  # a dict so the function below can change the number inside it


def _maybe_fail() -> None:
    """Called at the start of every tool to apply the chosen fault."""
    _calls["count"] += 1
    if FAULT == "slow":
        time.sleep(SLOW_SECONDS)
    elif FAULT == "error":
        raise RuntimeError("Accounts service unavailable (injected fault: error).")
    elif FAULT == "flaky" and _calls["count"] % 2 == 0:
        raise RuntimeError("Accounts service timed out (injected fault: flaky).")


READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


# The @server.tool(...) line ("decorator") registers the function as an MCP tool.
# MCP builds the tool's input schema from the parameter names and type hints,
# and uses the docstring as the description the model sees.

@server.tool(annotations=READ_ONLY)
def find_customer(email: str) -> dict:
    """Find an Orchard Ledger customer by their email address. Returns id, name, plan, billing period, account status and notes."""
    _maybe_fail()
    return service.find_customer(email)


@server.tool(annotations=READ_ONLY)
def list_invoices(customer_id: str) -> dict:
    """List a customer's invoices (id, date, kind, description, amount, status). Use find_customer first to get the customer id."""
    _maybe_fail()
    return {"invoices": service.list_invoices(customer_id)}


@server.tool(annotations=READ_ONLY)
def get_invoice(invoice_id: str) -> dict:
    """Get one invoice by id (for example INV-2041), including its notes."""
    _maybe_fail()
    return service.get_invoice(invoice_id)


@server.tool(annotations=ToolAnnotations(destructiveHint=True, idempotentHint=False, openWorldHint=False))
def issue_refund(invoice_id: str, requester_email: str, reason: str = "") -> dict:
    """Refund an invoice. requester_email must be the email address of the person asking. The service applies the refund policy and returns status refunded, refused or needs_approval with a reason."""
    _maybe_fail()
    return service.issue_refund(invoice_id, requester_email, reason)


def main() -> None:
    if FAULT == "down":
        print("orchard-accounts: injected fault 'down', exiting", file=sys.stderr)
        sys.exit(1)
    server.run()  # stdio transport: talk MCP over stdin/stdout


if __name__ == "__main__":
    main()
