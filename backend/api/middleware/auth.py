"""
backend/api/middleware/auth.py
==============================
JWT authentication for Supabase Auth.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import jwt, JWTError

from config import settings

security = HTTPBearer(auto_error=False)


@dataclass
class AuthenticatedUser:
    id: str
    email: Optional[str]
    jwt: str
    role: str = "authenticated"


def decode_jwt(token: str) -> dict:
    """Decode and validate JWT."""
    try:
        payload = jwt.decode(
            token,
            settings.supabase_jwt_secret,
            algorithms=["HS256"],
            audience="authenticated"
        )
        exp = payload.get("exp")
        if exp and datetime.fromtimestamp(exp, tz=timezone.utc) < datetime.now(timezone.utc):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired")
        return payload
    except JWTError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Invalid token: {e}")


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> AuthenticatedUser:
    """Dependency to get authenticated user."""
    if not credentials:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    payload = decode_jwt(credentials.credentials)
    user_id = payload.get("sub")
    
    if not user_id:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token missing user ID")
    
    user = AuthenticatedUser(
        id=user_id,
        email=payload.get("email"),
        jwt=credentials.credentials,
        role=payload.get("role", "authenticated")
    )
    
    request.state.user = user
    request.state.user_id = user.id
    return user


async def get_optional_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Optional[AuthenticatedUser]:
    """Optional authentication - returns None if not authenticated."""
    if not credentials:
        return None
    try:
        return await get_current_user(request, credentials)
    except HTTPException:
        return None
