"""Mock expense API protected by OAuth2 (client-credentials flow)."""
import sqlite3
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Form, HTTPException

from policypilot.api.auth import (
    ALLOWED_SCOPES,
    authenticate_client,
    issue_token,
    require_scope,
)
from policypilot.api.db import get_db, init_db
from policypilot.api.schemas import BudgetOut, ClaimIn, ClaimOut, EmployeeOut, TokenOut
from policypilot.config import TOKEN_TTL_SECONDS


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(title="PolicyPilot Expense API", lifespan=lifespan)


@app.post("/oauth/token", response_model=TokenOut)
def token(
    grant_type: str = Form(...),
    client_id: str = Form(...),
    client_secret: str = Form(...),
    scope: str = Form(""),
) -> TokenOut:
    if grant_type != "client_credentials":
        raise HTTPException(status_code=400, detail="unsupported grant_type")
    if not authenticate_client(client_id, client_secret):
        raise HTTPException(status_code=401, detail="invalid client credentials")
    requested = scope.split() if scope else sorted(ALLOWED_SCOPES)
    if not set(requested) <= ALLOWED_SCOPES:
        raise HTTPException(status_code=400, detail="invalid scope")
    return TokenOut(
        access_token=issue_token(client_id, requested),
        expires_in=TOKEN_TTL_SECONDS,
        scope=" ".join(requested),
    )


def _employee_row(conn: sqlite3.Connection, employee_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM employees WHERE employee_id = ?", (employee_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="employee not found")
    return row


@app.get("/employees/{employee_id}", response_model=EmployeeOut)
def get_employee(
    employee_id: str,
    conn: sqlite3.Connection = Depends(get_db),
    _: dict = Depends(require_scope("employees:read")),
) -> EmployeeOut:
    row = _employee_row(conn, employee_id)
    return EmployeeOut(**{k: row[k] for k in EmployeeOut.model_fields})


@app.get("/budgets/{employee_id}", response_model=BudgetOut)
def get_budget(
    employee_id: str,
    conn: sqlite3.Connection = Depends(get_db),
    _: dict = Depends(require_scope("employees:read")),
) -> BudgetOut:
    row = _employee_row(conn, employee_id)
    return BudgetOut(
        employee_id=employee_id,
        monthly_budget=row["monthly_budget"],
        spent_this_month=row["spent_this_month"],
        remaining=row["monthly_budget"] - row["spent_this_month"],
    )


@app.post("/claims", response_model=ClaimOut, status_code=201)
def create_claim(
    claim: ClaimIn,
    conn: sqlite3.Connection = Depends(get_db),
    _: dict = Depends(require_scope("claims:write")),
) -> ClaimOut:
    _employee_row(conn, claim.employee_id)
    cur = conn.execute(
        "INSERT INTO claims (employee_id, category, amount, vendor, claim_date, description)"
        " VALUES (?,?,?,?,?,?)",
        (
            claim.employee_id,
            claim.category,
            claim.amount,
            claim.vendor,
            claim.claim_date,
            claim.description,
        ),
    )
    conn.commit()
    return ClaimOut(**claim.model_dump(), claim_id=cur.lastrowid, status="submitted")


@app.get("/claims", response_model=list[ClaimOut])
def list_claims(
    employee_id: str,
    conn: sqlite3.Connection = Depends(get_db),
    _: dict = Depends(require_scope("claims:read")),
) -> list[ClaimOut]:
    rows = conn.execute(
        "SELECT * FROM claims WHERE employee_id = ? ORDER BY claim_id", (employee_id,)
    ).fetchall()
    return [
        ClaimOut(**{k: r[k] for k in ClaimOut.model_fields}) for r in rows
    ]