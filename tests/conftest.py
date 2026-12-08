from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from policypilot.api import db as dbmod
from policypilot.api.auth import issue_token
from policypilot.api.main import app

CSV = Path(__file__).resolve().parents[1] / "data" / "employees.csv"


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test.db"
    dbmod.init_db(db_file, CSV)

    def override():
        conn = dbmod.get_conn(db_file)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[dbmod.get_db] = override
    yield TestClient(app)
    app.dependency_overrides.clear()


def auth(scopes: list[str]) -> dict:
    return {"Authorization": f"Bearer {issue_token('test-client', scopes)}"}