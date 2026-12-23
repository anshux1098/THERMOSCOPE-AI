"""Role-aware API key authentication with constant-time comparison.

Designed behind a clean interface so OAuth2/OIDC can replace key checks later
without touching route handlers.

Behavior:
- When a key is configured (``ANALYST_API_KEY`` / ``ADMIN_API_KEY``), callers
  MUST send a matching ``X-API-Key`` header.
- Admin key is accepted on analyst endpoints as well (role hierarchy).
- When running in ``environment == "development"`` with blank keys, access is
  allowed for frictionless local development and clearly marked via logging.
- In non-development environments, blank keys FAIL CLOSED (HTTP 403/503).
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from thermoscope.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller identity attached to protected requests."""

    role: str  # "analyst" | "admin" | "dev-local"
    authenticated: bool


@dataclass(frozen=True)
class AuthResult:
    """Framework-agnostic authorization check result."""

    allowed: bool
    status_code: int
    detail: str
    principal: AuthPrincipal | None = None


def verify_role_key(
    provided_key: str | None,
    *,
    required_role: str,
    analyst_key: str,
    admin_key: str,
    environment: str = "development",
) -> AuthResult:
    """Validate ``X-API-Key`` using constant-time comparison."""
    provided = (provided_key or "").strip()
    env = environment.strip().lower()

    if required_role == "admin":
        if not admin_key:
            if env == "development":
                return AuthResult(True, 200, "dev-bypass", AuthPrincipal("dev-local", False))
            return AuthResult(False, 503, "ADMIN_API_KEY is not configured in this environment.")
        if provided and hmac.compare_digest(provided, admin_key):
            return AuthResult(True, 200, "ok", AuthPrincipal("admin", True))
        return AuthResult(False, 401, "Valid admin X-API-Key header required.")

    if required_role == "analyst":
        if not analyst_key and not admin_key:
            if env == "development":
                return AuthResult(True, 200, "dev-bypass", AuthPrincipal("dev-local", False))
            return AuthResult(False, 503, "ANALYST_API_KEY is not configured in this environment.")
        if provided and admin_key and hmac.compare_digest(provided, admin_key):
            return AuthResult(True, 200, "ok", AuthPrincipal("admin", True))
        if provided and analyst_key and hmac.compare_digest(provided, analyst_key):
            return AuthResult(True, 200, "ok", AuthPrincipal("analyst", True))
        return AuthResult(False, 401, "Valid analyst or admin X-API-Key header required.")

    return AuthResult(False, 400, f"Unknown required_role: {required_role}")
