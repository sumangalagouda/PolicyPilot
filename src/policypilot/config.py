"""Central configuration. Values come from environment variables, with dev defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

try:  # optional: read GROQ_API_KEY etc. from a local .env file
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DB_PATH = Path(os.getenv("POLICYPILOT_DB", str(DATA_DIR / "expenses.db")))

JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-secret-change-me-in-env-0123456789")
OAUTH_CLIENT_ID = os.getenv("OAUTH_CLIENT_ID", "policypilot-mcp")
OAUTH_CLIENT_SECRET = os.getenv("OAUTH_CLIENT_SECRET", "dev-client-secret")
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", "900"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("POLICYPILOT_MODEL", "llama-3.3-70b-versatile")

API_BASE_URL = os.getenv("POLICYPILOT_API_URL", "http://localhost:8000")