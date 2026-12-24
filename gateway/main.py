import asyncio
import random
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import authenticate_key
from gateway.cache import cache_stats, lookup_cache, messages_to_cache_text, should_use_cache, store_cache
from gateway.circuit_breaker import CircuitBreaker
from gateway.guardrails import (
    build_repair_messages,
    check_blocked_topics,
    extract_json_schema,
    redact_messages,
    validate_json_content,
)
from gateway.limits import check_budget, check_rate_limit, close_redis, record_usage
from gateway.router import build_route_candidates, parse_chaos_failed_provider
from gateway.tracing import enqueue_trace
from gateway.upstream import call_chat_completion, iter_stream_and_close, open_stream_chat_completion
from shared.models import ApiKey, Team
from shared.providers import estimate_cost_inr, get_providers, list_provider_names
from shared.schemas import ChatCompletionRequest

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES_PER_CANDIDATE = 1
_BACKOFF_BASE_SECONDS = 0.15

_http_client: httpx.AsyncClient | None = None
circuit_breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=30.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
    yield
    if _http_client is not None:
        await _http_client.aclose()
    await close_redis()


app = FastAPI(title="Tomato AI Platform: Gateway", version="0.4.0", lifespan=lifespan)


def _get_client() -> httpx.AsyncClient:
    assert _http_client is not None, "HTTP client not initialized"
    return _http_client


def _is_retryable_status(code: int) -> bool:
    return code in _RETRYABLE_STATUS_CODES or code >= 500


async def _backoff(attempt: int) -> None:
    delay = _BACKOFF_BASE_SECONDS * (2**attempt) + random.uniform(0, 0.05)
    await asyncio.sleep(delay)


def _emit_trace(payload: dict) -> None:
    try:
        asyncio.get_running_loop().create_task(enqueue_trace(payload))
    except RuntimeError:
        pass


def _error_json_response(
    status_code: int,
    message: str,
    error_type: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
        headers=headers,
    )


def _extract_assistant_content(body: dict) -> str | None:
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"]
    return None


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "gateway",
        "providers": list_provider_names(),
        "circuit_breakers": circuit_breaker.snapshot(),
        "cache": cache_stats.snapshot(),
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    auth: tuple[ApiKey, Team] = Depends(authenticate_key),
    x_tomato_chaos: str | None = Header(default=None),
):
    started_at = time.perf_counter()
    api_key, team = auth

    def trace(
        *,
        status_code: int,
        provider_name: str | None = None,
        model_name: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_inr: float = 0.0,
        cache_hit: bool = False,
        fallback_used: bool = False,
        pii_redacted_count: int = 0,
        error_type: str | None = None,
    ) -> None:
        _emit_trace(
            {
                "team_id": team.id,
                "api_key_id": api_key.id,
                "route_policy": team.routing_policy,
                "requested_model": request.model,
                "provider": provider_name,
                "model": model_name,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_inr": cost_inr,
                "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 2),
                "status_code": status_code,
                "cache_hit": cache_hit,
                "fallback_used": fallback_used,
                "pii_redacted_count": pii_redacted_count,
                "error_type": error_type,
            }
        )

    rpm_limit = api_key.rpm_limit or team.rpm_limit
    allowed, retry_after = await check_rate_limit(api_key.id, rpm_limit)
    if not allowed:
        trace(status_code=status.HTTP_429_TOO_MANY_REQUESTS, error_type="rate_limit_exceeded")
        return _error_json_response(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Rate limit exceeded ({rpm_limit} RPM). Retry in {retry_after}s.",
            "rate_limit_exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    budget_error = check_budget(team)
    if budget_error is not None:
        trace(status_code=status.HTTP_429_TOO_MANY_REQUESTS, error_type="budget_exceeded")
        return _error_json_response(status.HTTP_429_TOO_MANY_REQUESTS, budget_error, "budget_exceeded")

    blocked = check_blocked_topics(request.messages, team.blocked_topics or [])
    if blocked is not None:
        trace(status_code=status.HTTP_400_BAD_REQUEST, error_type="policy_violation")
        return _error_json_response(
            status.HTTP_400_BAD_REQUEST,
            f"Request blocked by team policy: topic '{blocked}' is not allowed.",
            "policy_violation",
        )

    redacted_messages, pii_count = redact_messages(request.messages)
    base_headers = {"X-Tomato-PII-Redacted": str(pii_count)} if pii_count > 0 else {}

    model_key = f"{request.model}:{team.routing_policy}"
    use_cache = should_use_cache(request) and x_tomato_chaos is None
    cache_text = messages_to_cache_text(redacted_messages) if use_cache else ""

    if use_cache:
        hit = await lookup_cache(team.id, model_key, cache_text)
        if hit is not None:
            cached_body, similarity = hit
            cache_stats.record_hit()
            trace(
                status_code=status.HTTP_200_OK,
                model_name=cached_body.get("model"),
                provider_name="cache",
                cache_hit=True,
                pii_redacted_count=pii_count,
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=cached_body,
                headers={
                    **base_headers,
                    "X-Tomato-Cache": "hit",
                    "X-Tomato-Cache-Similarity": str(similarity),
                    "X-Tomato-Policy": team.routing_policy,
                },
            )
        cache_stats.record_miss()
    else:
        cache_stats.record_skip()

    candidates = build_route_candidates(get_providers(), team.routing_policy, request.model)
    if not candidates:
        trace(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, pii_redacted_count=pii_count, error_type="no_providers")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": {"message": "No LLM providers configured", "type": "server_error"}},
        )

    chaos_failed_provider = parse_chaos_failed_provider(x_tomato_chaos)
    payload = request.model_dump(exclude_none=True)
    payload["messages"] = redacted_messages
    schema = extract_json_schema(request.response_format)
    client = _get_client()

    fallback_used = False
    last_status = status.HTTP_503_SERVICE_UNAVAILABLE
    last_error_body: dict | None = None
    last_error_message = "All upstream providers failed or are unavailable."

    for idx, candidate in enumerate(candidates):
        provider = candidate.provider
        if chaos_failed_provider == provider.name.lower():
            fallback_used = True
            last_error_message = f"Provider '{provider.name}' simulated as failed by X-Tomato-Chaos."
            continue

        if not circuit_breaker.allow(provider.name):
            fallback_used = True
            last_error_message = f"Circuit breaker open for provider '{provider.name}'."
            continue

        if idx > 0:
            fallback_used = True

        for attempt in range(_MAX_RETRIES_PER_CANDIDATE + 1):
            try:
                if request.stream:
                    upstream_resp = await open_stream_chat_completion(client, provider, candidate.model, payload)
                    if upstream_resp.status_code >= 400:
                        error_bytes = await upstream_resp.aread()
                        await upstream_resp.aclose()
                        last_status = upstream_resp.status_code
                        try:
                            last_error_body = upstream_resp.json()
                        except ValueError:
                            last_error_body = {
                                "error": {"message": error_bytes.decode(errors="ignore"), "type": "upstream_error"}
                            }

                        if not _is_retryable_status(upstream_resp.status_code):
                            trace(
                                status_code=upstream_resp.status_code,
                                provider_name=provider.name,
                                model_name=candidate.model,
                                fallback_used=fallback_used,
                                pii_redacted_count=pii_count,
                                error_type="upstream_error",
                            )
                            return JSONResponse(
                                status_code=upstream_resp.status_code,
                                content=last_error_body,
                                headers=base_headers,
                            )

                        circuit_breaker.record_failure(provider.name)
                        if attempt < _MAX_RETRIES_PER_CANDIDATE:
                            await _backoff(attempt)
                            continue
                        break

                    circuit_breaker.record_success(provider.name)
                    stream_usage = {"pt": 0, "ct": 0, "cost": 0.0}

                    async def _record_stream_usage(pt: int, ct: int, p=provider, m=candidate.model, fb=fallback_used) -> None:
                        cost = await record_usage(team.id, p, pt, ct)
                        stream_usage["pt"], stream_usage["ct"], stream_usage["cost"] = pt, ct, cost
                        trace(
                            status_code=status.HTTP_200_OK,
                            provider_name=p.name,
                            model_name=m,
                            prompt_tokens=pt,
                            completion_tokens=ct,
                            cost_inr=cost,
                            fallback_used=fb,
                            pii_redacted_count=pii_count,
                        )

                    return StreamingResponse(
                        iter_stream_and_close(upstream_resp, on_usage=_record_stream_usage),
                        media_type="text/event-stream",
                        headers={
                            **base_headers,
                            "Cache-Control": "no-cache",
                            "X-Tomato-Cache": "skip",
                            "X-Tomato-Provider": provider.name,
                            "X-Tomato-Model": candidate.model,
                            "X-Tomato-Fallback": str(fallback_used).lower(),
                            "X-Tomato-Policy": team.routing_policy,
                        },
                    )

                response = await call_chat_completion(client, provider, candidate.model, payload)
                if response.status_code >= 400:
                    last_status = response.status_code
                    try:
                        last_error_body = response.json()
                    except ValueError:
                        last_error_body = {"error": {"message": response.text, "type": "upstream_error"}}

                    if not _is_retryable_status(response.status_code):
                        trace(
                            status_code=response.status_code,
                            provider_name=provider.name,
                            model_name=candidate.model,
                            fallback_used=fallback_used,
                            pii_redacted_count=pii_count,
                            error_type="upstream_error",
                        )
                        return JSONResponse(
                            status_code=response.status_code,
                            content=last_error_body,
                            headers=base_headers,
                        )

                    circuit_breaker.record_failure(provider.name)
                    if attempt < _MAX_RETRIES_PER_CANDIDATE:
                        await _backoff(attempt)
                        continue
                    break

                circuit_breaker.record_success(provider.name)
                body = response.json()
                total_pt = 0
                total_ct = 0
                total_cost = 0.0
                usage = body.get("usage")
                if isinstance(usage, dict):
                    pt = usage.get("prompt_tokens")
                    ct = usage.get("completion_tokens")
                    if isinstance(pt, int) and isinstance(ct, int):
                        total_pt += pt
                        total_ct += ct
                        total_cost += await record_usage(team.id, provider, pt, ct)

                response_headers = {
                    **base_headers,
                    "X-Tomato-Cache": "miss" if use_cache else "skip",
                    "X-Tomato-Provider": provider.name,
                    "X-Tomato-Model": candidate.model,
                    "X-Tomato-Fallback": str(fallback_used).lower(),
                    "X-Tomato-Policy": team.routing_policy,
                }

                schema_valid = True
                if schema is not None:
                    content = _extract_assistant_content(body) or ""
                    validation_err = validate_json_content(content, schema)
                    if validation_err is not None:
                        repair_payload = {
                            **payload,
                            "messages": build_repair_messages(redacted_messages, content, validation_err, schema),
                        }
                        repair_resp = await call_chat_completion(client, provider, candidate.model, repair_payload)
                        if repair_resp.status_code < 400:
                            repair_body = repair_resp.json()
                            repair_usage = repair_body.get("usage")
                            if isinstance(repair_usage, dict):
                                rpt = repair_usage.get("prompt_tokens")
                                rct = repair_usage.get("completion_tokens")
                                if isinstance(rpt, int) and isinstance(rct, int):
                                    total_pt += rpt
                                    total_ct += rct
                                    total_cost += await record_usage(team.id, provider, rpt, rct)
                            body = repair_body
                            response_headers["X-Tomato-Schema-Repair"] = "true"
                            repaired_content = _extract_assistant_content(body) or ""
                            schema_valid = validate_json_content(repaired_content, schema) is None
                        else:
                            schema_valid = False

                if use_cache and schema_valid:
                    await store_cache(team.id, model_key, cache_text, body)

                trace(
                    status_code=response.status_code,
                    provider_name=provider.name,
                    model_name=candidate.model,
                    prompt_tokens=total_pt,
                    completion_tokens=total_ct,
                    cost_inr=total_cost or estimate_cost_inr(provider, total_pt, total_ct),
                    fallback_used=fallback_used,
                    pii_redacted_count=pii_count,
                )
                return JSONResponse(status_code=response.status_code, content=body, headers=response_headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                circuit_breaker.record_failure(provider.name)
                last_status = (
                    status.HTTP_504_GATEWAY_TIMEOUT
                    if isinstance(exc, httpx.TimeoutException)
                    else status.HTTP_502_BAD_GATEWAY
                )
                last_error_body = None
                last_error_message = f"Upstream error on '{provider.name}': {exc}"
                if attempt < _MAX_RETRIES_PER_CANDIDATE:
                    await _backoff(attempt)
                    continue
                break

    trace(
        status_code=last_status,
        fallback_used=fallback_used,
        pii_redacted_count=pii_count,
        error_type="upstream_unavailable",
    )
    if last_error_body is not None:
        return JSONResponse(
            status_code=last_status,
            content=last_error_body,
            headers={**base_headers, "X-Tomato-Fallback": str(fallback_used).lower()},
        )
    return _error_json_response(
        last_status,
        last_error_message,
        "upstream_unavailable",
        headers={**base_headers, "X-Tomato-Fallback": str(fallback_used).lower()},
    )
