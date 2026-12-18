"""In-memory tools backed by data/employees.csv, so evaluation runs without the API server."""
import csv
from pathlib import Path
from typing import Any, Optional

from policypilot.config import DATA_DIR


class CsvTools:
    def __init__(self, past_claims: Optional[list[dict[str, Any]]] = None, outage: bool = False,
                 employees_path: Optional[Path] = None) -> None:
        self.past_claims = past_claims or []
        self.outage = outage
        self._rows: dict[str, dict[str, str]] = {}
        with open(employees_path or DATA_DIR / "employees.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self._rows[row["employee_id"]] = row

    def _error(self, employee_id: str) -> Optional[dict[str, Any]]:
        if self.outage:
            return {"error": "service_unavailable", "detail": "simulated outage", "retryable": True}
        if employee_id not in self._rows:
            return {"error": "not_found", "detail": "employee not found", "retryable": False}
        return None

    def get_employee(self, employee_id: str) -> dict[str, Any]:
        err = self._error(employee_id)
        if err:
            return err
        row = self._rows[employee_id]
        return {k: (row[k] or None) for k in ("employee_id", "name", "role", "department", "manager_id")}

    def get_budget(self, employee_id: str) -> dict[str, Any]:
        err = self._error(employee_id)
        if err:
            return err
        row = self._rows[employee_id]
        monthly, spent = float(row["monthly_budget"]), float(row["spent_this_month"])
        return {"employee_id": employee_id, "monthly_budget": monthly,
                "spent_this_month": spent, "remaining": monthly - spent}

    def list_claims(self, employee_id: str) -> dict[str, Any]:
        return self._error(employee_id) or {"claims": self.past_claims}

    def submit_claim(self, **kwargs: Any) -> dict[str, Any]:
        return {"claim_id": len(self.past_claims) + 1, "status": "submitted", **kwargs}