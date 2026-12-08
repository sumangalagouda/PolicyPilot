"""SQLite setup and seeding from data/employees.csv."""
import csv
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

from policypilot.config import DATA_DIR, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    department TEXT NOT NULL,
    manager_id TEXT,
    monthly_budget REAL NOT NULL,
    spent_this_month REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS claims (
    claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    category TEXT NOT NULL,
    amount REAL NOT NULL,
    vendor TEXT NOT NULL,
    claim_date TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'submitted',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);
"""


def get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None, csv_path: Optional[Path] = None) -> None:
    """Create tables and load employees from the CSV (safe to run repeatedly)."""
    csv_path = csv_path or (DATA_DIR / "employees.csv")
    conn = get_conn(db_path)
    try:
        conn.executescript(SCHEMA)
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                conn.execute(
                    "INSERT OR REPLACE INTO employees VALUES (?,?,?,?,?,?,?)",
                    (
                        row["employee_id"],
                        row["name"],
                        row["role"],
                        row["department"],
                        row["manager_id"] or None,
                        float(row["monthly_budget"]),
                        float(row["spent_this_month"]),
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def get_db() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency: one connection per request."""
    conn = get_conn()
    try:
        yield conn
    finally:
        conn.close()