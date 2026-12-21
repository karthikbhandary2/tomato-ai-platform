# Tomato AI Platform

Internal OpenAI-compatible LLM gateway, control plane, async trace pipeline, eval runner, and refund-resolution agent for Tomato's 40 product teams.

## Architecture

- `gateway/` (`:8000`): OpenAI-compatible API (`POST /v1/chat/completions`) with SSE streaming and tool calls.
- `control_plane/` (`:8001`): Teams, API keys, budgets, routing policies, prompt registry, and `/api/eval/*` hooks.
- `shared/`: Settings, SQLAlchemy models, provider registry, key hashing, and request schemas.
- `workers/`: Async trace worker (Redis Streams to Postgres) and eval runner (Day 4).
- `ui/`: Streamlit admin and observability dashboard (Day 4).
- `agent/`: Refund-resolution agent calling the gateway only (Day 5).

## Quickstart

Install dependencies locally with `uv`:

```bash
uv sync
```

Run the stack with Docker Compose:

```bash
cp .env.example .env
# Add OPENROUTER_API_KEY in .env (and optionally GROQ_API_KEY)
docker compose up --build
```

Create a team and receive an API key:

```bash
curl -X POST http://localhost:8001/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 500, "blocked_topics": ["competitor pricing"]}'
```

List provider names accepted by `X-Tomato-Chaos: fail-provider=<name>`:

```bash
curl http://localhost:8001/api/eval/providers
```

Send a chat completion request through the gateway:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer <api_key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}]
  }'
```

## 5-Day Roadmap

- Day 1: Foundation, DB schema, config-driven OpenRouter upstream, `POST /v1/chat/completions` (streaming and tool calls), `/api/eval/*` hooks.
- Day 2: Routing policies (`cheapest`, `fastest`, `best quality`), retries with backoff, circuit breaker, chaos header fallback, Redis RPM and INR budget enforcement.
- Day 3: Per-team `pgvector` semantic cache, PII redaction (phone, email, Aadhaar, PAN), blocked topics, JSON-schema repair retry.
- Day 4: Async trace pipeline (Redis Streams to Postgres), prompt registry and eval runner, Streamlit dashboard.
- Day 5: Refund-resolution agent, end-to-end test suite, 50-concurrent-stream load test, and walkthrough docs.
