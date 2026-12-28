"""Backend token verification and transactional request budgets."""
import os
from datetime import datetime, timezone
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from database.research import get_engine, run, utc_now

bearer = HTTPBearer(auto_error=False)


def validate_supabase_token(token: str) -> str:
    base = os.environ.get("SUPABASE_URL", "").rstrip("/")
    publishable = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "")
    if not base.startswith("https://") or not publishable:
        raise HTTPException(503, "Sign-in is unavailable")
    try:
        response = httpx.get(f"{base}/auth/v1/user", headers={
            "apikey": publishable, "Authorization": f"Bearer {token}",
        }, timeout=5, follow_redirects=False)
        if response.status_code in (401, 403):
            raise HTTPException(401, "Invalid or expired session")
        response.raise_for_status()
        claims = response.json()
        if claims.get("is_anonymous") or claims.get("role") != "authenticated":
            raise HTTPException(401, "An authenticated account is required")
        return str(UUID(claims["id"]))
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        raise HTTPException(503, "Sign-in verification is unavailable") from error


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    if credentials is None or not 12 <= len(credentials.credentials) <= 8192:
        raise HTTPException(401, "Sign-in required", headers={"WWW-Authenticate": "Bearer"})
    user_id = validate_supabase_token(credentials.credentials)
    with get_engine().begin() as conn:
        run(conn, """INSERT INTO users (id,created_at) VALUES (:id,:at)
            ON CONFLICT (id) DO NOTHING""", id=user_id, at=utc_now())
        role = run(conn, "SELECT role FROM users WHERE id=:id", id=user_id).scalar_one()
    return {"id": user_id, "role": role}


def admin_user(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "Administrator access required")
    return user


def use_quota(engine, bucket: str, quotas: list[tuple[str, int]], *, minute=False):
    period = datetime.now(timezone.utc).isoformat()[:16 if minute else 10]
    with engine.begin() as conn:
        for subject, cap in quotas:
            result = run(conn, """INSERT INTO api_quotas VALUES (:bucket,:subject,:period,1)
                ON CONFLICT (bucket,subject,period) DO UPDATE SET count=api_quotas.count+1
                WHERE api_quotas.count < :cap RETURNING count""",
                bucket=bucket, subject=subject, period=period, cap=cap).scalar()
            if result is None:
                raise HTTPException(429, "Request quota reached", headers={"Retry-After": "60" if minute else "3600"})
