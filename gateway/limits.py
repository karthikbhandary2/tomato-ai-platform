import time
import uuid

from redis.asyncio import Redis
from sqlalchemy import update

from shared.config import get_settings
from shared.db import AsyncSessionLocal
from shared.models import Team
from shared.providers import ProviderConfig, estimate_cost_inr

_redis_client: Redis | None = None


def get_redis() -> Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = Redis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis_client


async def close_redis() -> None:
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None


async def check_rate_limit(key_id: str, rpm_limit: int, redis: Redis | None = None) -> tuple[bool, int]:
    """Sliding 60s window RPM check. Returns (allowed, retry_after_seconds)."""
    client = redis or get_redis()
    now = time.time()
    window_start = now - 60.0
    redis_key = f"ratelimit:{key_id}"
    member = f"{now}:{uuid.uuid4().hex[:8]}"

    pipe = client.pipeline(transaction=True)
    pipe.zremrangebyscore(redis_key, 0, window_start)
    pipe.zadd(redis_key, {member: now})
    pipe.zcard(redis_key)
    pipe.expire(redis_key, 65)
    results = await pipe.execute()

    count = int(results[2])
    if count > rpm_limit:
        await client.zrem(redis_key, member)
        oldest = await client.zrange(redis_key, 0, 0, withscores=True)
        retry_after = max(1, int(60 - (now - oldest[0][1]))) if oldest else 60
        return False, retry_after
    return True, 0


def check_budget(team: Team) -> str | None:
    """Return error message if the team exhausted its INR or token budget."""
    if team.budget_inr > 0 and team.spent_inr >= team.budget_inr:
        return f"INR budget exceeded ({team.spent_inr:.4f}/{team.budget_inr:.2f})"
    if team.budget_tokens is not None and team.budget_tokens > 0 and team.tokens_used >= team.budget_tokens:
        return f"Token budget exceeded ({team.tokens_used}/{team.budget_tokens})"
    return None


async def record_usage(
    team_id: str,
    provider: ProviderConfig,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Persist exact provider token counts and estimated INR cost."""
    total_tokens = prompt_tokens + completion_tokens
    if total_tokens <= 0:
        return 0.0
    cost_inr = estimate_cost_inr(provider, prompt_tokens, completion_tokens)
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Team)
            .where(Team.id == team_id)
            .values(
                tokens_used=Team.tokens_used + total_tokens,
                spent_inr=Team.spent_inr + cost_inr,
            )
        )
        await session.commit()
    return cost_inr
