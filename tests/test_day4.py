from types import SimpleNamespace

from fastapi.testclient import TestClient

from control_plane.main import _percentile
from gateway import main as gateway_main
from gateway.auth import authenticate_key
from gateway.cache import CacheStats
from shared.prompts import extract_variables, render_prompt
from workers.eval_runner import _score_accuracy
from workers.trace_worker import build_trace_row


def test_prompt_extract_and_render():
    tpl = "Order {{order_id}} for {{customer}}: {{reason}}."
    assert extract_variables(tpl) == ["customer", "order_id", "reason"]
    rendered = render_prompt(tpl, {"order_id": "ORD-7", "customer": "Asha"})
    assert rendered == "Order ORD-7 for Asha: {{reason}}."


def test_build_trace_row():
    row = build_trace_row(
        {
            "team_id": "team-1",
            "route_policy": "cheapest",
            "provider": "openrouter",
            "model": "model-a",
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "cost_inr": 0.05,
            "latency_ms": 123.4,
            "status_code": 200,
            "cache_hit": False,
            "fallback_used": True,
            "pii_redacted_count": 2,
        }
    )
    assert row.team_id == "team-1"
    assert row.provider == "openrouter"
    assert row.prompt_tokens == 12
    assert row.fallback_used is True
    assert row.pii_redacted_count == 2


def test_eval_accuracy_scoring():
    assert _score_accuracy("Decision: APPROVED for refund.", "approved") == 1.0
    assert _score_accuracy("Decision: denied", "approved") == 0.0


def test_percentile_calculation():
    assert _percentile([], 50) == 0.0
    assert _percentile([10, 20, 30, 40, 50], 50) == 30
    assert _percentile([10, 20, 30, 40, 50], 95) == 50


def test_gateway_emits_trace_on_cache_hit(monkeypatch):
    emitted: list[dict] = []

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

    async def ok_limit(_k: str, _r: int):
        return True, 0

    async def fake_hit(_team_id: str, _model_key: str, _text: str):
        return {"id": "cached-1", "model": "model-a", "choices": []}, 0.99

    gateway_main.app.dependency_overrides[authenticate_key] = fake_auth
    monkeypatch.setattr(gateway_main, "check_rate_limit", ok_limit)
    monkeypatch.setattr(gateway_main, "lookup_cache", fake_hit)
    monkeypatch.setattr(gateway_main, "cache_stats", CacheStats())
    monkeypatch.setattr(gateway_main, "_emit_trace", lambda payload: emitted.append(payload))

    try:
        with TestClient(gateway_main.app) as client:
            resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer tmt_test"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Call 9876543210"}]},
            )
    finally:
        gateway_main.app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert len(emitted) == 1
    assert emitted[0]["cache_hit"] is True
    assert emitted[0]["provider"] == "cache"
    assert emitted[0]["pii_redacted_count"] == 1
    assert emitted[0]["status_code"] == 200
    assert emitted[0]["latency_ms"] >= 0
