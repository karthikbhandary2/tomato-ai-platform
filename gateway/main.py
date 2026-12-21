from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import authenticate_key
from gateway.upstream import call_chat_completion, iter_stream_and_close, open_stream_chat_completion
from shared.models import ApiKey, Team
from shared.providers import get_providers, list_provider_names
from shared.schemas import ChatCompletionRequest

_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
    yield
    if _http_client is not None:
        await _http_client.aclose()


app = FastAPI(title="Tomato AI Platform: Gateway", version="0.1.0", lifespan=lifespan)


def _get_client() -> httpx.AsyncClient:
    assert _http_client is not None, "HTTP client not initialized"
    return _http_client


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "service": "gateway", "providers": list_provider_names()}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    auth: tuple[ApiKey, Team] = Depends(authenticate_key),
):
    _api_key, _team = auth
    providers = get_providers()
    if not providers:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": {"message": "No LLM providers configured", "type": "server_error"}},
        )

    provider = providers[0]
    if not provider.api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": {"message": f"API key not configured for provider '{provider.name}'", "type": "server_error"}},
        )

    payload = request.model_dump(exclude_none=True)
    client = _get_client()

    if request.stream:
        upstream_resp = await open_stream_chat_completion(client, provider, payload)
        if upstream_resp.status_code >= 400:
            error_bytes = await upstream_resp.aread()
            await upstream_resp.aclose()
            try:
                return JSONResponse(status_code=upstream_resp.status_code, content=upstream_resp.json())
            except ValueError:
                return JSONResponse(
                    status_code=upstream_resp.status_code,
                    content={"error": {"message": error_bytes.decode(errors="ignore"), "type": "upstream_error"}},
                )

        return StreamingResponse(
            iter_stream_and_close(upstream_resp),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Tomato-Provider": provider.name},
        )

    response = await call_chat_completion(client, provider, payload)
    if response.status_code >= 400:
        return JSONResponse(status_code=response.status_code, content=response.json())

    return JSONResponse(
        status_code=response.status_code,
        content=response.json(),
        headers={"X-Tomato-Provider": provider.name},
    )
