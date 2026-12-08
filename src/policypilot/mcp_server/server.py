"""MCP server exposing the expense API as tools for the agent.

Run with:  python -m policypilot.mcp_server.server
"""
import functools
from typing import Any, Callable, Optional

from mcp.server.fastmcp import FastMCP

from policypilot.mcp_server.client import ExpenseClient
from policypilot.mcp_server.errors import ToolError

mcp = FastMCP("policypilot-tools")

_client: Optional[ExpenseClient] = None


def get_client() -> ExpenseClient:
    global _client
    if _client is None:
        _client = ExpenseClient()
    return _client


def _guard(fn: Callable[..., dict]) -> Callable[..., dict]:
    """Turn any failure into a structured error dict instead of a crash or stack trace."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            return fn(*args, **kwargs)
        except ToolError as exc:
            return exc.to_dict()
        except Exception:
            return {"error": "internal_error", "detail": "unexpected tool failure", "retryable": False}

    return wrapper


@mcp.tool()
@_guard
def get_employee(employee_id: str) -> dict:
    """Return an employee's profile: name, role, department and manager."""
    return get_client().request("GET", f"/employees/{employee_id}")


@mcp.tool()
@_guard
def get_budget(employee_id: str) -> dict:
    """Return an employee's monthly budget, amount spent this month and remaining amount."""
    return get_client().request("GET", f"/budgets/{employee_id}")


@mcp.tool()
@_guard
def list_claims(employee_id: str) -> dict:
    """List an employee's previous claims (use this to detect duplicate claims)."""
    claims = get_client().request("GET", "/claims", params={"employee_id": employee_id})
    return {"claims": claims}


@mcp.tool()
@_guard
def submit_claim(
    employee_id: str,
    category: str,
    amount: float,
    vendor: str,
    claim_date: str,
    description: str = "",
) -> dict:
    """Submit an expense claim. claim_date is an ISO date such as 2026-11-20."""
    return get_client().request(
        "POST",
        "/claims",
        json={
            "employee_id": employee_id,
            "category": category,
            "amount": amount,
            "vendor": vendor,
            "claim_date": claim_date,
            "description": description,
        },
    )


if __name__ == "__main__":
    mcp.run()