"""Chapter 22.2: authenticated variant of the local teaching service."""

import os
from secrets import compare_digest

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader

from .app import chat, stream


def create_app() -> FastAPI:
    """Read configuration once; refuse to start without a configured key."""
    keys = tuple(
        key.encode("utf-8")
        for item in os.getenv("VALID_API_KEYS", "").split(",")
        if (key := item.strip())
    )
    if not keys:
        raise RuntimeError("Set VALID_API_KEYS before starting the protected service.")

    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def verify_api_key(request_key: str | None = Depends(header)) -> None:
        if not request_key or not any(
            compare_digest(request_key.encode("utf-8"), key) for key in keys
        ):
            raise HTTPException(status_code=401, detail="Invalid API key")

    app = FastAPI(title="Reference agent: API-key example")
    protected = [Depends(verify_api_key)]
    app.add_api_route("/chat", chat, methods=["POST"], dependencies=protected)
    app.add_api_route("/stream", stream, methods=["POST"], dependencies=protected)
    return app
