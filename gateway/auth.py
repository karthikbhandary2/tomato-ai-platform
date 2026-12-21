from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from shared.db import get_db
from shared.models import ApiKey, Team
from shared.security import hash_api_key


async def authenticate_key(
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> tuple[ApiKey, Team]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Missing or invalid Authorization Bearer token", "type": "auth_error"}},
        )

    raw_key = authorization.removeprefix("Bearer ").strip()
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Empty API key", "type": "auth_error"}},
        )

    key_hash = hash_api_key(raw_key)
    stmt = (
        select(ApiKey)
        .options(selectinload(ApiKey.team))
        .where(ApiKey.key_hash == key_hash, ApiKey.is_active.is_(True))
    )
    result = await db.execute(stmt)
    api_key = result.scalar_one_or_none()

    if api_key is None or api_key.team is None or not api_key.team.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Invalid or inactive API key", "type": "auth_error"}},
        )

    return api_key, api_key.team
