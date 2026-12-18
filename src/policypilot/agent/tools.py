"""Tool access for the agent. ServerTools calls the same tool functions the MCP server exposes."""
from typing import Protocol


class Tools(Protocol):
    def get_employee(self, employee_id: str) -> dict: ...
    def get_budget(self, employee_id: str) -> dict: ...
    def list_claims(self, employee_id: str) -> dict: ...
    def submit_claim(self, employee_id: str, category: str, amount: float,
                     vendor: str, claim_date: str, description: str = "") -> dict: ...


class ServerTools:
    """In-process access to the MCP server's tool functions (same retry, auth and error handling)."""

    def __init__(self) -> None:
        from policypilot.mcp_server import server  # lazy: keeps the mcp import out of tests

        self._server = server

    def get_employee(self, employee_id: str) -> dict:
        return self._server.get_employee(employee_id)

    def get_budget(self, employee_id: str) -> dict:
        return self._server.get_budget(employee_id)

    def list_claims(self, employee_id: str) -> dict:
        return self._server.list_claims(employee_id)

    def submit_claim(self, employee_id: str, category: str, amount: float,
                     vendor: str, claim_date: str, description: str = "") -> dict:
        return self._server.submit_claim(employee_id, category, amount, vendor, claim_date, description)