import httpx
import pytest
from tenacity import wait_none

from policypilot.mcp_server import server
from policypilot.mcp_server.client import ExpenseClient
from policypilot.mcp_server.errors import ToolError

TOKEN = {"access_token": "tok", "token_type": "bearer", "expires_in": 900, "scope": "x"}
EMPLOYEE = {"employee_id": "E101", "name": "Asha Rao", "role": "Employee",
            "department": "Engineering", "manager_id": "M201"}


def make_client(resource_handler):
    """Build a client on a fake transport; resource_handler(request, n) answers API calls."""
    calls = {"token": 0, "resource": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth/token":
            calls["token"] += 1
            return httpx.Response(200, json=TOKEN)
        calls["resource"] += 1
        return resource_handler(request, calls["resource"])

    client = ExpenseClient(
        base_url="http://test",
        client_id="c",
        client_secret="s",
        transport=httpx.MockTransport(handler),
        max_attempts=3,
        wait=wait_none(),
    )
    return client, calls


def test_success():
    client, _ = make_client(lambda req, n: httpx.Response(200, json=EMPLOYEE))
    assert client.request("GET", "/employees/E101") == EMPLOYEE


def test_token_is_cached():
    client, calls = make_client(lambda req, n: httpx.Response(200, json=EMPLOYEE))
    client.request("GET", "/employees/E101")
    client.request("GET", "/employees/E101")
    assert calls["token"] == 1


def test_retries_then_succeeds():
    def handler(req, n):
        return httpx.Response(503) if n < 3 else httpx.Response(200, json=EMPLOYEE)

    client, calls = make_client(handler)
    assert client.request("GET", "/employees/E101") == EMPLOYEE
    assert calls["resource"] == 3


def test_gives_up_after_max_attempts():
    client, calls = make_client(lambda req, n: httpx.Response(503))
    with pytest.raises(ToolError) as exc:
        client.request("GET", "/employees/E101")
    assert exc.value.code == "service_unavailable"
    assert exc.value.retryable is True
    assert calls["resource"] == 3


def test_404_is_not_retried():
    client, calls = make_client(
        lambda req, n: httpx.Response(404, json={"detail": "employee not found"})
    )
    with pytest.raises(ToolError) as exc:
        client.request("GET", "/employees/NOPE")
    assert exc.value.code == "not_found"
    assert calls["resource"] == 1


def test_timeout_is_retried():
    def handler(req, n):
        raise httpx.ReadTimeout("timed out")

    client, calls = make_client(handler)
    with pytest.raises(ToolError) as exc:
        client.request("GET", "/employees/E101")
    assert exc.value.code == "service_unavailable"
    assert calls["resource"] == 3


def test_token_refreshed_after_401():
    def handler(req, n):
        return httpx.Response(401) if n == 1 else httpx.Response(200, json=EMPLOYEE)

    client, calls = make_client(handler)
    assert client.request("GET", "/employees/E101") == EMPLOYEE
    assert calls["token"] == 2


def test_bad_credentials_give_auth_failed():
    transport = httpx.MockTransport(lambda req: httpx.Response(401))
    client = ExpenseClient(base_url="http://test", client_id="c", client_secret="bad",
                           transport=transport, wait=wait_none())
    with pytest.raises(ToolError) as exc:
        client.request("GET", "/employees/E101")
    assert exc.value.code == "auth_failed"


def test_tool_returns_error_dict_instead_of_raising(monkeypatch):
    client, _ = make_client(lambda req, n: httpx.Response(404, json={"detail": "employee not found"}))
    monkeypatch.setattr(server, "_client", client)
    result = server.get_employee("NOPE")
    assert result["error"] == "not_found"


def test_tool_success(monkeypatch):
    client, _ = make_client(lambda req, n: httpx.Response(200, json=EMPLOYEE))
    monkeypatch.setattr(server, "_client", client)
    assert server.get_employee("E101")["name"] == "Asha Rao"