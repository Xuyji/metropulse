"""The app reads everything through the API contracts.

METROPULSE_API_URL set -> HTTP to a running API (the docker-compose setup).
Unset -> the same FastAPI app in-process (single-process local runs and tests).
"""

from __future__ import annotations

import os
from typing import Any

import httpx


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


class Api:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = base_url or os.environ.get("METROPULSE_API_URL")
        if self.base_url:
            self._client: Any = httpx.Client(
                base_url=self.base_url,
                timeout=180,
                # retries connection failures only (never a request the server received)
                transport=httpx.HTTPTransport(retries=2),
            )
            self.mode = f"HTTP {self.base_url}"
        else:
            from fastapi.testclient import TestClient

            from metropulse.api.main import app

            self._client = TestClient(app)
            self.mode = "embedded (in-process API)"

    def _handle(self, r: Any) -> Any:
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(r.status_code, str(detail))
        return r.json()

    def get(self, path: str, **params: Any) -> Any:
        clean = {k: v for k, v in params.items() if v is not None}
        try:
            return self._handle(self._client.get(path, params=clean))
        except httpx.HTTPError as e:  # network failure to a remote API
            raise ApiError(503, f"API unreachable at {self.base_url}: {e}") from e

    def post(self, path: str, body: dict[str, Any]) -> Any:
        try:
            return self._handle(self._client.post(path, json=body))
        except httpx.HTTPError as e:
            raise ApiError(503, f"API unreachable at {self.base_url}: {e}") from e
