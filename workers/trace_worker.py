import asyncio
import json
import logging
from datetime import datetime, timezone

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from shared.config import get_settings
from shared.db import AsyncSessionLocal, init_db
from shared.models import Trace

logger = logging.getLogger("tomato.trace_worker")
CONSUMER_GROUP = "trace_writers"
CONSUMER_NAME = "worker-1"


def _parse_datetime(raw: str | None) -> datetime:
    if raw:
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def build_trace_row(event: dict) -> Trace:
    return Trace(
        team_id=str(event["team_id"]),
        api_key_id=event.get("api_key_id"),
        route_policy=str(event.get("route_policy", "cheapest")),
        requested_model=str(event.get("requested_model", "auto")),
        provider=event.get("provider"),
        model=event.get("model"),
        prompt_tokens=int(event.get("prompt_tokens", 0)),
        completion_tokens=int(event.get("completion_tokens", 0)),
        cost_inr=float(event.get("cost_inr", 0.0)),
        latency_ms=float(event.get("latency_ms", 0.0)),
        status_code=int(event.get("status_code", 200)),
        cache_hit=bool(event.get("cache_hit", False)),
        fallback_used=bool(event.get("fallback_used", False)),
        pii_redacted_count=int(event.get("pii_redacted_count", 0)),
        error_type=event.get("error_type"),
        created_at=_parse_datetime(event.get("created_at")),
    )


async def ensure_group(redis: Redis, stream_key: str) -> None:
    try:
        await redis.xgroup_create(stream_key, CONSUMER_GROUP, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def run_trace_worker() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    await init_db()
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    stream_key = settings.trace_stream_key
    await ensure_group(redis, stream_key)
    logger.info("Trace worker consuming stream '%s'", stream_key)

    try:
        while True:
            entries = await redis.xreadgroup(
                CONSUMER_GROUP,
                CONSUMER_NAME,
                {stream_key: ">"},
                count=50,
                block=2000,
            )
            if not entries:
                continue

            rows: list[Trace] = []
            ack_ids: list[str] = []
            for _stream, messages in entries:
                for msg_id, fields in messages:
                    ack_ids.append(msg_id)
                    raw = fields.get("event")
                    if not raw:
                        continue
                    try:
                        rows.append(build_trace_row(json.loads(raw)))
                    except Exception as exc:
                        logger.warning("Skipping malformed trace %s: %s", msg_id, exc)

            if rows:
                async with AsyncSessionLocal() as session:
                    session.add_all(rows)
                    await session.commit()
                logger.info("Flushed %d traces to Postgres", len(rows))

            if ack_ids:
                await redis.xack(stream_key, CONSUMER_GROUP, *ack_ids)
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(run_trace_worker())
