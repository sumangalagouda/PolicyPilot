"""HTTP client for the expense API: OAuth token cache, retry with backoff, structured errors."""
import time
from typing import Any, Optional

import httpx
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from policypilot.config import API_BASE_URL, OAUTH_CLIENT_ID, OAUTH_CLIENT_SECRET
from policypilot.mcp_server.errors import ToolError

DEFAULT_SCOPE = "employees:read claims:read claims:write"
TOKEN_REFRESH_MARGIN = 30  # refresh this many seconds before expiry


class _Retryable(Exception):
    """Internal signal: 5xx or a rejected token, worth another attempt."""


def _detail(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except Exception:
        return resp.text


class ExpenseClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        scope: str = DEFAULT_SCOPE,
        timeout: float = 5.0,
        max_attempts: int = 3,
        wait: Optional[wait_base] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url or API_BASE_URL, timeout=timeout, transport=transport
        )
        self._client_id = client_id or OAUTH_CLIENT_ID
        self._client_secret = client_secret or OAUTH_CLIENT_SECRET
        self._scope = scope
        self._max_attempts = max_attempts
        self._wait = wait or wait_exponential(multiplier=0.5, min=0.5, max=4)
        self._token: Optional[str] = None
        self._expires_at = 0.0

    def close(self) -> None:
        self._http.close()

    def _get_token(self) -> str:
        if self._token and time.monotonic() < self._expires_at:
            return self._token
        resp = self._http.post(
            "/oauth/token",
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": self._scope,
            },
        )
        if resp.status_code in (400, 401):
            raise ToolError("auth_failed", "could not obtain an access token")
        if resp.status_code >= 500:
            raise _Retryable("token endpoint unavailable")
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        self._expires_at = time.monotonic() + body["expires_in"] - TOKEN_REFRESH_MARGIN
        return self._token

    def _send_once(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        token = self._get_token()
        resp = self._http.request(
            method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs
        )
        if resp.status_code == 401:
            self._token = None  # force a fresh token on the next attempt
            raise _Retryable("token rejected")
        if resp.status_code >= 500:
            raise _Retryable(f"server error {resp.status_code}")
        return resp

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Call the API with retries; raise ToolError with a structured code on failure."""
        resp: Optional[httpx.Response] = None
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(self._max_attempts),
                wait=self._wait,
                retry=retry_if_exception_type((_Retryable, httpx.TransportError)),
                reraise=True,
            ):
                with attempt:
                    resp = self._send_once(method, path, **kwargs)
        except (_Retryable, httpx.TransportError) as exc:
            raise ToolError(
                "service_unavailable",
                "the expense API did not respond after retries",
                retryable=True,
            ) from exc

        assert resp is not None
        if resp.status_code == 404:
            raise ToolError("not_found", _detail(resp))
        if resp.status_code == 403:
            raise ToolError("forbidden", _detail(resp))
        if resp.status_code >= 400:
            raise ToolError("bad_request", _detail(resp))
        return resp.json()