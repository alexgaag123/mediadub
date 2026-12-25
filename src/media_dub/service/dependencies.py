import os
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from secrets import compare_digest

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

import media_dub.common.database as db
from media_dub.service.schemas import Login, TokenResponse

security = HTTPBearer(auto_error=False)
TOKEN_TTL = timedelta(hours=1)


def get_db() -> Generator[Session]:
    with db.get_db_session() as session:
        yield session


def auth_settings() -> tuple[str, str, str]:
    username = os.getenv("API_USERNAME", "")
    password = os.getenv("API_PASSWORD", "")
    secret = os.getenv("JWT_SECRET", "")
    if not username or not password or len(secret.encode()) < 32:
        raise HTTPException(503, "Authentication is not configured")
    return username, password, secret


def issue_token(login: Login) -> TokenResponse:
    username, password, secret = auth_settings()
    valid_user = compare_digest(login.username.encode(), username.encode())
    valid_password = compare_digest(login.password.get_secret_value().encode(), password.encode())
    if not (valid_user and valid_password):
        raise HTTPException(401, "Invalid username or password")

    now = datetime.now(UTC)
    token = jwt.encode(
        {"sub": username, "iat": now, "exp": now + TOKEN_TTL}, secret, algorithm="HS256"
    )
    return TokenResponse(access_token=token, expires_in=int(TOKEN_TTL.total_seconds()))


def verify_jwt(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> None:
    if credentials is not None:
        username, _, secret = auth_settings()
        try:
            jwt.decode(
                credentials.credentials,
                secret,
                algorithms=["HS256"],
                options={"require": ["sub", "exp"]},
                subject=username,
            )
            return
        except jwt.InvalidTokenError:
            pass
    raise HTTPException(401, "Missing or invalid token", headers={"WWW-Authenticate": "Bearer"})
