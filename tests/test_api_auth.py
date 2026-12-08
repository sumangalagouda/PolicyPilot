from policypilot.api.auth import issue_token
from policypilot.config import OAUTH_CLIENT_ID, OAUTH_CLIENT_SECRET

from conftest import auth


def test_token_endpoint_ok(client):
    r = client.post(
        "/oauth/token",
        data={
            "grant_type": "client_credentials",
            "client_id": OAUTH_CLIENT_ID,
            "client_secret": OAUTH_CLIENT_SECRET,
        },
    )
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"


def test_token_bad_secret_is_401(client):
    r = client.post(
        "/oauth/token",
        data={"grant_type": "client_credentials", "client_id": OAUTH_CLIENT_ID, "client_secret": "nope"},
    )
    assert r.status_code == 401


def test_no_token_is_401(client):
    assert client.get("/employees/E101").status_code == 401


def test_wrong_scope_is_403(client):
    r = client.get("/employees/E101", headers=auth(["claims:read"]))
    assert r.status_code == 403


def test_expired_token_is_401(client):
    expired = issue_token("test-client", ["employees:read"], ttl=-10)
    r = client.get("/employees/E101", headers={"Authorization": f"Bearer {expired}"})
    assert r.status_code == 401


def test_get_employee_ok(client):
    r = client.get("/employees/E101", headers=auth(["employees:read"]))
    assert r.status_code == 200
    assert r.json()["name"] == "Asha Rao"


def test_unknown_employee_is_404(client):
    r = client.get("/employees/NOPE", headers=auth(["employees:read"]))
    assert r.status_code == 404


def test_budget_remaining(client):
    r = client.get("/budgets/E104", headers=auth(["employees:read"]))
    assert r.json()["remaining"] == 8000


def test_create_and_list_claims(client):
    body = {
        "employee_id": "E101",
        "category": "Hotel",
        "amount": 5500,
        "vendor": "Taj",
        "claim_date": "2026-11-20",
    }
    r = client.post("/claims", json=body, headers=auth(["claims:write"]))
    assert r.status_code == 201
    r = client.get("/claims", params={"employee_id": "E101"}, headers=auth(["claims:read"]))
    assert len(r.json()) == 1
    assert r.json()[0]["vendor"] == "Taj"