"""Admin authentication utilities using signed JWT tokens.

Protects administrative endpoints (status updates, category/department overrides,
and unmasked admin views) while leaving citizen submission and tracking public.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional
import hmac
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.config import settings

ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 12

bearer_scheme = HTTPBearer(auto_error=False)


def verify_admin_credentials(username: str, password: str) -> bool:
    """Constant-time credential comparison against configured admin account."""
    user_ok = hmac.compare_digest(username.strip(), settings.ADMIN_USERNAME)
    pass_ok = hmac.compare_digest(password, settings.ADMIN_PASSWORD)
    return user_ok and pass_ok


def create_admin_token(username: str) -> str:
    """Issue a signed JWT token for an authenticated administrator."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": "admin",
        "iat": now,
        "exp": now + timedelta(hours=TOKEN_EXPIRE_HOURS),
    }
    return jwt.encode(payload, settings.ADMIN_SECRET_KEY, algorithm=ALGORITHM)


def decode_admin_token(token: str) -> Optional[str]:
    """Validate JWT token and return admin username if valid, else None."""
    try:
        payload = jwt.decode(token, settings.ADMIN_SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("role") != "admin":
            return None
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


def get_optional_admin(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Optional[str]:
    """Return admin username if valid Bearer token is present, otherwise None."""
    if not credentials:
        return None
    return decode_admin_token(credentials.credentials)


def require_admin(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> str:
    """Enforce valid admin authentication for protected endpoints."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required.",
        )
    username = decode_admin_token(credentials.credentials)
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired admin token.",
        )
    return username
