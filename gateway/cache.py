import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from shared.config import get_settings
from shared.db import AsyncSessionLocal
from shared.models import EMBEDDING_DIM, SemanticCacheEntry
from shared.schemas import ChatCompletionRequest

_WORD_RE = re.compile(r"[a-z0-9]+")


def embed_text(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic L2-normalized token and trigram hash embedding (zero ML deps)."""
    vec = [0.0] * dim
    normalized = " ".join(_WORD_RE.findall(text.lower()))
    if not normalized:
        return vec

    features: list[tuple[str, float]] = [(w, 2.0) for w in normalized.split()]
    padded = f" {normalized} "
    if len(padded) >= 3:
        for i in range(len(padded) - 2):
            features.append((padded[i : i + 3], 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def messages_to_cache_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(f"{role}: {content}")
        elif isinstance(content, list):
            text = " ".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
            if text:
                parts.append(f"{role}: {text}")
    return "\n".join(parts)


def should_use_cache(request: ChatCompletionRequest) -> bool:
    """Bypass cache for streaming, tool calls, or non-deterministic sampling."""
    if not get_settings().cache_enabled:
        return False
    if request.stream or request.tools:
        return False
    if request.temperature is not None and request.temperature > 0:
        return False
    if any(msg.get("role") == "tool" for msg in request.messages):
        return False
    return True


class CacheStats:
    def __init__(self) -> None:
        self.hits = 0
        self.misses = 0
        self.skips = 0

    def record_hit(self) -> None:
        self.hits += 1

    def record_miss(self) -> None:
        self.misses += 1

    def record_skip(self) -> None:
        self.skips += 1

    def snapshot(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "skips": self.skips,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }


cache_stats = CacheStats()


async def lookup_cache(team_id: str, model_key: str, prompt_text: str) -> tuple[dict[str, Any], float] | None:
    settings = get_settings()
    vector = embed_text(prompt_text)
    now = datetime.now(timezone.utc)
    distance = SemanticCacheEntry.embedding.cosine_distance(vector).label("distance")

    stmt = (
        select(SemanticCacheEntry.response_json, distance)
        .where(
            SemanticCacheEntry.team_id == team_id,
            SemanticCacheEntry.model_key == model_key,
            SemanticCacheEntry.expires_at > now,
        )
        .order_by(distance.asc())
        .limit(1)
    )
    async with AsyncSessionLocal() as session:
        row = (await session.execute(stmt)).first()

    if row is None:
        return None
    response_json, dist = row
    similarity = 1.0 - float(dist)
    if similarity >= settings.cache_similarity_threshold:
        return response_json, round(similarity, 4)
    return None


async def store_cache(team_id: str, model_key: str, prompt_text: str, response_json: dict[str, Any]) -> None:
    ttl = get_settings().cache_ttl_seconds
    entry = SemanticCacheEntry(
        team_id=team_id,
        model_key=model_key,
        prompt_text=prompt_text,
        embedding=embed_text(prompt_text),
        response_json=response_json,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl),
    )
    async with AsyncSessionLocal() as session:
        session.add(entry)
        await session.commit()
