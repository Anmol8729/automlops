"""API key authentication helper for protected endpoints."""

import hmac
from typing import Optional
from fastapi import Header, HTTPException, status

from backend.pipeline.state_manager import load_active_project


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    """Validate X-API-Key against state/active_project.json."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )

    project = load_active_project()
    expected_key = project.get("api_key")
    if not expected_key or not hmac.compare_digest(x_api_key, str(expected_key)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key.",
        )

    return x_api_key
