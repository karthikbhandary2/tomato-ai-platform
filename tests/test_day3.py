import json
import math
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from gateway import main as gateway_main
from gateway.auth import authenticate_key
from gateway.cache import CacheStats, embed_text, should_use_cache
from gateway.circuit_breaker import CircuitBreaker
from gateway.guardrails import check_blocked_topics, redact_messages, redact_pii, validate_json_content
from shared.providers import ProviderConfig
from shared.schemas import ChatCompletionRequest


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _test_provider() -> list[ProviderConfig]:
    return [
        ProviderConfig(
            name="openrouter",
            base_url="https://openrouter.example/v1",
            api_key="or-key",
            default_model="model-a",
            fallback_model="model-a",
        )
    ]


def _fake_auth(blocked_topics: list[str] | None = None):
    async def _auth():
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
                blocked_topics=blocked_topics or [],
            ),
        )

    return _auth


def test_pii_redaction_patterns_and_order():
    text = "Call +91 9876543210, email user@tomato.in, Aadhaar 1234 5678 9012, PAN ABCDE1234F."
    clean, counts = redact_pii(text)
    assert "[PHONE_REDACTED]" in clean
    assert "[EMAIL_REDACTED]" in clean
    assert "[AADHAAR_REDACTED]" in clean
    assert "[PAN_REDACTED]" in clean
    assert "9876543210" not in clean
    assert "user@tomato.in" not in clean
    assert "1234 5678 9012" not in clean
    assert "ABCDE1234F" not in clean
    assert counts == {"email": 1, "aadhaar": 1, "pan": 1, "phone": 1}


def test_redact_messages_handles_text_and_lists():
    msgs = [{"role": "user", "content": "My phone is 9876543210"}]
    redacted, count = redact_messages(msgs)
    assert count == 1
    assert redacted[0]["content"] == "My phone is [PHONE_REDACTED]"
    assert "9876543210" in msgs[0]["content"]


def test_blocked_topics():
    msgs = [{"role": "user", "content": "Tell me about Competitor Pricing today"}]
    assert check_blocked_topics(msgs, ["competitor pricing"]) == "competitor pricing"
    assert check_blocked_topics(msgs, ["refunds"]) is None


def test_json_schema_validation():
    schema = {"type": "object", "required": ["status"], "properties": {"status": {"type": "string"}}}
    assert validate_json_content('{"status": "ok"}', schema) is None
    assert "Invalid JSON" in (validate_json_content("not json", schema) or "")
    assert "Schema validation failed" in (validate_json_content('{"other": 1}', schema) or "")


def test_embedding_similarity_and_cache_bypass():
    v1 = embed_text("What is the refund policy for late orders?")
    v2 = embed_text("What is the refund policy for late order?")
    v3 = embed_text("How do I rotate Kubernetes TLS certificates?")
    assert _cosine(v1, v2) > 0.90
    assert _cosine(v1, v3) < 0.50

    assert should_use_cache(ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": "hi"}])) is True
    assert (
        should_use_cache(ChatCompletionRequest(model="auto", stream=True, messages=[{"role": "user", "content": "hi"}]))
        is False
    )
    assert (
        should_use_cache(
            ChatCompletionRequest(
                model="auto",
                tools=[{"type": "function", "function": {"name": "f"}}],
                messages=[{"role": "user", "content": "hi"}],
            )
        )
        is False
    )
    assert (
        should_use_cache(
            ChatCompletionRequest(model="auto", temperature=0.7, messages=[{"role": "user", "content": "hi"}])
        )
        is False
    )


def test_gateway_blocks_disallowed_topic(monkeypatch):
    async def ok_limit(_k: str, _r: int):
        return True, 0

    gateway_main.app.dependency_overrides[authenticate_key] = _fake_auth(blocked_topics=["competitor pricing"])
    monkeypatch.setattr(gateway_main, "check_rate_limit", ok_limit)
    try:
        with TestClient(gateway_main.app) as client:
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer tmt_test"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Show competitor pricing"}]},
            )
    finally:
        gateway_main.app.dependency_overrides.clear()

    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "policy_violation"


def test_gateway_redacts_pii_and_repairs_json_schema(monkeypatch):
    seen_payloads: list[dict] = []
    call_count = 0

    async def ok_limit(_k: str, _r: int):
        return True, 0

    async def fake_usage(_team_id: str, _provider: ProviderConfig, _pt: int, _ct: int):
        return 0.0

    async def no_cache(_team_id: str, _model_key: str, _text: str):
        return None

    async def noop_store(_team_id: str, _model_key: str, _text: str, _resp: dict):
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        content = "oops not json" if call_count == 1 else '{"ok": true}'
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{call_count}",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    gateway_main.app.dependency_overrides[authenticate_key] = _fake_auth()
    monkeypatch.setattr(gateway_main, "get_providers", _test_provider)
    monkeypatch.setattr(gateway_main, "check_rate_limit", ok_limit)
    monkeypatch.setattr(gateway_main, "record_usage", fake_usage)
    monkeypatch.setattr(gateway_main, "lookup_cache", no_cache)
    monkeypatch.setattr(gateway_main, "store_cache", noop_store)
    monkeypatch.setattr(gateway_main, "circuit_breaker", CircuitBreaker())
    monkeypatch.setattr(gateway_main, "cache_stats", CacheStats())

    try:
        with TestClient(gateway_main.app) as client:
            gateway_main._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer tmt_test"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Email me at bob@example.com"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "reply",
                            "schema": {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
                        },
                    },
                },
            )
    finally:
        gateway_main.app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert call_count == 2
    assert resp.headers["X-Tomato-PII-Redacted"] == "1"
    assert resp.headers["X-Tomato-Schema-Repair"] == "true"
    assert "bob@example.com" not in json.dumps(seen_payloads[0])
    assert "[EMAIL_REDACTED]" in seen_payloads[0]["messages"][0]["content"]
    assert json.loads(resp.json()["choices"][0]["message"]["content"]) == {"ok": True}


def test_gateway_returns_semantic_cache_hit(monkeypatch):
    cached = {
        "id": "chatcmpl-cached",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "cached reply"}, "finish_reason": "stop"}],
    }

    async def ok_limit(_k: str, _r: int):
        return True, 0

    async def fake_hit(_team_id: str, _model_key: str, _text: str):
        return cached, 0.98

    gateway_main.app.dependency_overrides[authenticate_key] = _fake_auth()
    monkeypatch.setattr(gateway_main, "check_rate_limit", ok_limit)
    monkeypatch.setattr(gateway_main, "lookup_cache", fake_hit)
    monkeypatch.setattr(gateway_main, "cache_stats", CacheStats())

    try:
        with TestClient(gateway_main.app) as client:
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer tmt_test"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        gateway_main.app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["X-Tomato-Cache"] == "hit"
    assert resp.headers["X-Tomato-Cache-Similarity"] == "0.98"
    assert resp.json()["id"] == "chatcmpl-cached"
