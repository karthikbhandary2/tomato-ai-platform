import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway import main as gateway_main
from gateway.auth import authenticate_key
from gateway.circuit_breaker import CircuitBreaker
from gateway.limits import check_budget
from gateway.router import build_route_candidates, parse_chaos_failed_provider
from gateway.upstream import _extract_usage_from_sse
from shared.providers import ProviderConfig


def _sample_providers() -> list[ProviderConfig]:
    return [
        ProviderConfig(
            name="openrouter",
            base_url="https://openrouter.example/v1",
            api_key="or-key",
            default_model="model-a",
            fallback_model="model-b",
            cost_rank=1,
            speed_rank=2,
            quality_rank=1,
        ),
        ProviderConfig(
            name="groq",
            base_url="https://groq.example/v1",
            api_key="groq-key",
            default_model="groq-fast",
            fallback_model="groq-fast",
            cost_rank=2,
            speed_rank=1,
            quality_rank=2,
        ),
    ]


def test_circuit_breaker_transitions():
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
    assert cb.allow("openrouter") is True
    assert cb.status("openrouter") == "closed"

    cb.record_failure("openrouter")
    assert cb.status("openrouter") == "closed"

    cb.record_failure("openrouter")
    assert cb.status("openrouter") == "open"
    assert cb.allow("openrouter") is False

    time.sleep(0.06)
    assert cb.allow("openrouter") is True
    assert cb.status("openrouter") == "half_open"

    cb.record_failure("openrouter")
    assert cb.status("openrouter") == "open"

    time.sleep(0.06)
    assert cb.allow("openrouter") is True
    cb.record_success("openrouter")
    assert cb.status("openrouter") == "closed"


def test_parse_chaos_header():
    assert parse_chaos_failed_provider("fail-provider=openrouter") == "openrouter"
    assert parse_chaos_failed_provider("foo=bar, fail-provider=Groq") == "groq"
    assert parse_chaos_failed_provider(None) is None
    assert parse_chaos_failed_provider("fail-provider=") is None


def test_routing_policies_order_candidates():
    providers = _sample_providers()

    cheapest = build_route_candidates(providers, "cheapest", "auto")
    assert [(c.provider.name, c.model) for c in cheapest] == [
        ("openrouter", "model-a"),
        ("openrouter", "model-b"),
        ("groq", "groq-fast"),
    ]

    fastest = build_route_candidates(providers, "fastest", "auto")
    assert fastest[0].provider.name == "groq"

    quality = build_route_candidates(providers, "best quality", "auto")
    assert quality[0].provider.name == "openrouter"


def test_check_budget():
    ok_team = SimpleNamespace(budget_inr=100.0, spent_inr=10.0, budget_tokens=1000, tokens_used=200)
    assert check_budget(ok_team) is None

    inr_exhausted = SimpleNamespace(budget_inr=10.0, spent_inr=10.0, budget_tokens=None, tokens_used=0)
    assert "INR budget exceeded" in (check_budget(inr_exhausted) or "")

    tok_exhausted = SimpleNamespace(budget_inr=0.0, spent_inr=0.0, budget_tokens=500, tokens_used=500)
    assert "Token budget exceeded" in (check_budget(tok_exhausted) or "")


def test_extract_usage_from_sse():
    sse = (
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":4,"total_tokens":15}}\n\n'
        "data: [DONE]\n\n"
    )
    assert _extract_usage_from_sse(sse) == (11, 4)


def test_gateway_chaos_header_fails_over_to_second_provider(monkeypatch):
    providers = _sample_providers()
    recorded_usage: list[tuple[str, str, int, int]] = []

    async def fake_auth():
        return (
            SimpleNamespace(id="key-1", rpm_limit=60),
            SimpleNamespace(
                id="team-1",
                routing_policy="cheapest",
                rpm_limit=60,
                budget_inr=100.0,
                spent_inr=0.0,
                budget_tokens=None,
                tokens_used=0,
                blocked_topics=[],
            ),
        )

    async def fake_rate_limit(_key_id: str, _rpm: int):
        return True, 0

    async def fake_record_usage(team_id: str, provider: ProviderConfig, pt: int, ct: int):
        recorded_usage.append((team_id, provider.name, pt, ct))
        return 0.0

    called_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_hosts.append(request.url.host)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            },
        )

    gateway_main.app.dependency_overrides[authenticate_key] = fake_auth
    monkeypatch.setattr(gateway_main, "get_providers", lambda: providers)
    monkeypatch.setattr(gateway_main, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(gateway_main, "record_usage", fake_record_usage)
    monkeypatch.setattr(gateway_main, "circuit_breaker", CircuitBreaker(failure_threshold=3, recovery_timeout=30.0))
    gateway_main._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        with TestClient(gateway_main.app) as client:
            # TestClient runs lifespan; reattach mock transport after lifespan initializes _http_client.
            gateway_main._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer tmt_test", "X-Tomato-Chaos": "fail-provider=openrouter"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        gateway_main.app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Provider"] == "groq"
    assert resp.headers["X-Tomato-Fallback"] == "true"
    assert called_hosts == ["groq.example"]
    assert recorded_usage == [("team-1", "groq", 7, 3)]
