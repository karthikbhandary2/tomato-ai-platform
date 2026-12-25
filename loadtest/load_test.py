import asyncio
import math
import time
from types import SimpleNamespace

import httpx

from gateway import main as gateway_main
from gateway.auth import authenticate_key
from gateway.cache import CacheStats
from gateway.circuit_breaker import CircuitBreaker
from shared.providers import ProviderConfig

CONCURRENCY = 50
SSE_BODY = (
    b'data: {"id":"mock-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
    b'data: {"id":"mock-1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}\n\n'
    b"data: [DONE]\n\n"
)


class _FastSSEStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield SSE_BODY

    async def aclose(self) -> None:
        return None


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


async def run_load_test(concurrency: int = CONCURRENCY) -> dict[str, float | int]:
    async def fake_auth():
        return (
            SimpleNamespace(id="load-key", rpm_limit=10000),
            SimpleNamespace(
                id="load-team",
                routing_policy="cheapest",
                rpm_limit=10000,
                budget_inr=100000.0,
                spent_inr=0.0,
                budget_tokens=None,
                tokens_used=0,
                blocked_topics=[],
            ),
        )

    async def ok_limit(_k: str, _r: int):
        return True, 0

    async def noop_usage(_team_id: str, _provider: ProviderConfig, _pt: int, _ct: int):
        return 0.0

    async def noop_trace(_payload: dict):
        return None

    provider = ProviderConfig(
        name="mock",
        base_url="http://mock.local/v1",
        api_key="mock-key",
        default_model="mock-model",
        fallback_model="mock-model",
    )

    gateway_main.app.dependency_overrides[authenticate_key] = fake_auth
    gateway_main.get_providers = lambda: [provider]
    gateway_main.check_rate_limit = ok_limit
    gateway_main.record_usage = noop_usage
    gateway_main.enqueue_trace = noop_trace
    gateway_main.circuit_breaker = CircuitBreaker(failure_threshold=10, recovery_timeout=30.0)
    gateway_main.cache_stats = CacheStats()

    mock_upstream = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FastSSEStream())
        )
    )
    gateway_main._http_client = mock_upstream

    latencies_ms: list[float] = []
    errors = 0
    started_all = time.perf_counter()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_main.app),
            base_url="http://gateway.local",
        ) as client:

            async def one_stream() -> None:
                nonlocal errors
                t0 = time.perf_counter()
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer tmt_load"},
                    json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "ping"}]},
                ) as resp:
                    if resp.status_code != 200:
                        errors += 1
                    async for _chunk in resp.aiter_bytes():
                        pass
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            await asyncio.gather(*(one_stream() for _ in range(concurrency)))
    finally:
        await mock_upstream.aclose()
        gateway_main.app.dependency_overrides.clear()

    wall_ms = (time.perf_counter() - started_all) * 1000.0
    return {
        "concurrency": concurrency,
        "succeeded": concurrency - errors,
        "errors": errors,
        "p50_ms": round(_percentile(latencies_ms, 50), 2),
        "p95_ms": round(_percentile(latencies_ms, 95), 2),
        "max_ms": round(max(latencies_ms), 2),
        "total_wall_ms": round(wall_ms, 2),
    }


if __name__ == "__main__":
    summary = asyncio.run(run_load_test(CONCURRENCY))
    print(summary)
