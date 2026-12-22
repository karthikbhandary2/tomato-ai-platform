import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from shared.config import get_settings
from shared.providers import ProviderConfig


def _build_headers(provider: ProviderConfig) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
    }
    if provider.extra_headers:
        headers.update(provider.extra_headers)
    return headers


async def call_chat_completion(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    model: str,
    payload: dict[str, Any],
) -> httpx.Response:
    body = {**payload, "model": model, "stream": False}
    timeout = get_settings().upstream_timeout_seconds
    return await client.post(
        f"{provider.base_url}/chat/completions",
        headers=_build_headers(provider),
        json=body,
        timeout=timeout,
    )


async def open_stream_chat_completion(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    model: str,
    payload: dict[str, Any],
) -> httpx.Response:
    """Open an SSE stream response so callers can inspect status codes before sending headers."""
    body = {**payload, "model": model, "stream": True}
    body.setdefault("stream_options", {"include_usage": True})
    timeout = get_settings().upstream_timeout_seconds
    request = client.build_request(
        "POST",
        f"{provider.base_url}/chat/completions",
        headers=_build_headers(provider),
        json=body,
        timeout=timeout,
    )
    return await client.send(request, stream=True)


def _extract_usage_from_sse(buffer: str) -> tuple[int, int] | None:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    for line in buffer.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        usage = event.get("usage")
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if isinstance(pt, int) and isinstance(ct, int):
                prompt_tokens, completion_tokens = pt, ct
    if prompt_tokens is None or completion_tokens is None:
        return None
    return prompt_tokens, completion_tokens


async def iter_stream_and_close(
    response: httpx.Response,
    on_usage: Callable[[int, int], Awaitable[None]] | None = None,
) -> AsyncIterator[bytes]:
    buffer = ""
    usage: tuple[int, int] | None = None
    try:
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            if on_usage is not None:
                buffer += chunk.decode("utf-8", errors="ignore")
                if "\n\n" in buffer or "\r\n\r\n" in buffer:
                    found = _extract_usage_from_sse(buffer)
                    if found is not None:
                        usage = found
                    buffer = buffer.rsplit("\n", 1)[-1]
            yield chunk
    finally:
        await response.aclose()
        if on_usage is not None:
            if usage is None and buffer:
                usage = _extract_usage_from_sse(buffer)
            if usage is not None:
                await on_usage(usage[0], usage[1])
