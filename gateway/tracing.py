import json
import logging
from datetime import datetime, timezone
from typing import Any

from gateway.limits import get_redis
from shared.config import get_settings

logger = logging.getLogger("tomato.tracing")


async def enqueue_trace(trace: dict[str, Any]) -> None:
    """Push a trace event to Redis Streams without failing the hot path."""
    payload = {
        **trace,
        "created_at": trace.get("created_at") or datetime.now(timezone.utc).isoformat(),
    }
    try:
        redis = get_redis()
        await redis.xadd(
            get_settings().trace_stream_key,
            {"event": json.dumps(payload)},
            maxlen=10000,
            approximate=True,
        )
    except Exception as exc:
        logger.warning("Failed to enqueue trace event: %s", exc)
