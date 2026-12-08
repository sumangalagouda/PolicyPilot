"""Pydantic models for request and response bodies."""
from typing import Optional

from pydantic import BaseModel, Field


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    scope: str


class EmployeeOut(BaseModel):
    employee_id: str
    name: str
    role: str
    department: str
    manager_id: Optional[str] = None


class BudgetOut(BaseModel):
    employee_id: str
    monthly_budget: float
    spent_this_month: float
    remaining: float


class ClaimIn(BaseModel):
    employee_id: str
    category: str
    amount: float = Field(gt=0)
    vendor: str
    claim_date: str  # ISO date, e.g. 2026-11-20
    description: str = ""


class ClaimOut(ClaimIn):
    claim_id: int
    status: str