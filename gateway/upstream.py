from collections.abc import AsyncIterator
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


def _resolve_model(provider: ProviderConfig, requested_model: str) -> str:
    # Unknown model names (including "auto") route to the provider default.
    if not requested_model or requested_model == "auto":
        return provider.default_model
    return requested_model


async def call_chat_completion(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    payload: dict[str, Any],
) -> httpx.Response:
    body = {**payload, "model": _resolve_model(provider, payload.get("model", "auto")), "stream": False}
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
    payload: dict[str, Any],
) -> httpx.Response:
    """Open an SSE stream response so callers can inspect status codes before sending headers."""
    body = {**payload, "model": _resolve_model(provider, payload.get("model", "auto")), "stream": True}
    timeout = get_settings().upstream_timeout_seconds
    request = client.build_request(
        "POST",
        f"{provider.base_url}/chat/completions",
        headers=_build_headers(provider),
        json=body,
        timeout=timeout,
    )
    return await client.send(request, stream=True)


async def iter_stream_and_close(response: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in response.aiter_bytes():
            if chunk:
                yield chunk
    finally:
        await response.aclose()
