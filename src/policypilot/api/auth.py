"""OAuth2 client-credentials helpers: issue and verify short-lived JWT access tokens."""
import hmac
import time
from typing import Callable, Optional

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer

from policypilot.config import (
    JWT_SECRET,
    OAUTH_CLIENT_ID,
    OAUTH_CLIENT_SECRET,
    TOKEN_TTL_SECONDS,
)

ALLOWED_SCOPES = {"employees:read", "claims:read", "claims:write"}
ALGORITHM = "HS256"

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/oauth/token")


def authenticate_client(client_id: str, client_secret: str) -> bool:
    ok_id = hmac.compare_digest(client_id, OAUTH_CLIENT_ID)
    ok_secret = hmac.compare_digest(client_secret, OAUTH_CLIENT_SECRET)
    return ok_id and ok_secret


def issue_token(client_id: str, scopes: list[str], ttl: Optional[int] = None) -> str:
    ttl = TOKEN_TTL_SECONDS if ttl is None else ttl
    payload = {
        "sub": client_id,
        "scope": " ".join(scopes),
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)


def require_scope(scope: str) -> Callable[[str], dict]:
    def checker(token: str = Depends(oauth2_scheme)) -> dict:
        try:
            data = jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])
        except jwt.PyJWTError:
            raise HTTPException(status_code=401, detail="invalid or expired token")
        if scope not in data.get("scope", "").split():
            raise HTTPException(status_code=403, detail=f"missing scope: {scope}")
        return data

    return checker