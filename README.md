# Tomato AI Platform

Internal OpenAI-compatible LLM gateway, control plane, async trace pipeline, eval runner, Streamlit dashboard, and refund-resolution agent for Tomato's 40 product teams.

## Architecture

- `gateway/` (`:8000`): OpenAI-compatible API (`POST /v1/chat/completions`) with SSE streaming, tool calls, routing policies, retries with backoff, circuit breaker, chaos header, Redis RPM/budget checks, PII redaction, blocked topics, JSON-schema repair retry, and per-team `pgvector` semantic cache.
- `control_plane/` (`:8001`): Teams, API keys, budgets, routing policies, prompt registry, eval datasets/runs, traces, metrics, and `/api/eval/*` hooks.
- `workers/trace_worker.py`: Consumes Redis Stream `tomato:traces` via consumer group and batch-inserts traces into Postgres.
- `workers/eval_runner.py`: Polls pending `eval_runs` and compares prompt versions across models on accuracy, latency, and INR cost through the gateway.
- `ui/app.py`: Streamlit admin and observability dashboard (`clickhouse` dark telemetry tokens).
- `agent/refund_agent.py`: Refund-resolution agent using the official `openai` SDK pointed exclusively at the gateway, with `lookup_order` and `issue_refund` tools over the mock `orders` table in Postgres.
- `shared/`: Settings, SQLAlchemy models, prompt renderer, provider registry, key hashing, and request schemas.

## Required Contract and Eval Hooks

- `POST /v1/chat/completions`: OpenAI-compatible (`Authorization: Bearer <key>`, `stream: true`, `tools`, `response_format`).
- `X-Tomato-Chaos: fail-provider=<name>`: skips that provider for the current request without tripping the global circuit breaker.
- `POST /api/eval/team` (gated by `ENABLE_EVAL_HOOKS`): accepts optional `{"rpm", "budget_inr", "blocked_topics", "routing_policy"}` and returns `{"api_key", "team_id", "name"}`.
- `GET /api/eval/providers` (gated by `ENABLE_EVAL_HOOKS`): returns `{"providers": ["<name>", ...]}`.
- Unknown model names (including `"model": "auto"`) route using the team's policy.

## Quickstart

### Docker Compose

```bash
cp .env.example .env
# Set POSTGRES_PASSWORD, matching DATABASE_URL, and OPENROUTER_API_KEY
# Optionally set GROQ_API_KEY to enable a second real provider for chaos failover
docker compose up --build
```

### Local development with `uv`

```bash
uv sync
docker compose up -d postgres redis

# Separate terminals
uv run uvicorn control_plane.main:app --host 0.0.0.0 --port 8001 --reload
uv run uvicorn gateway.main:app --host 0.0.0.0 --port 8000 --reload
uv run python -m workers.trace_worker
uv run python -m workers.eval_runner
uv run streamlit run ui/app.py
```

Run the refund-resolution agent through the gateway:

```bash
uv run python -m agent.refund_agent \
  --api-key <api_key> \
  --message "Please refund ORD-101, wrong item delivered."
```

## Load Test (50 Concurrent SSE Streams)

Measured with `PYTHONPATH=. uv run python -m loadtest.load_test` against the FastAPI gateway with an in-process mock SSE upstream (provider latency excluded):

| Metric | Value |
|---|---|
| Concurrency | 50 streams |
| Succeeded | 50 |
| Errors | 0 |
| p50 overhead | 32.12 ms |
| p95 overhead | 52.55 ms |
| Max overhead | 83.08 ms |
| Total wall time | 91.71 ms |

Run the test suite:

```bash
PYTHONPATH=. uv run pytest -v
```

## Walkthrough Notes

1. **Where the hot path ends:** The synchronous path does auth, Redis RPM check, budget check, blocked-topic check, PII redaction, optional semantic cache lookup, upstream call (with circuit breaker and retries), and response streaming. Trace persistence is pushed off the hot path via `asyncio.create_task(enqueue_trace(...))` to Redis Streams (`tomato:traces`), and `workers/trace_worker.py` batch-inserts into Postgres.
2. **Circuit breaker state machine:** Each provider starts `closed`. After 3 consecutive retryable failures (`429`, `5xx`, timeout, or transport error), it moves to `open` and fast-fails requests to the next candidate without network calls. After 30 seconds (`recovery_timeout`), the next request moves it to `half_open` as a probe: success resets it to `closed`, failure reopens it immediately. The `X-Tomato-Chaos` header bypasses the provider for that single request without mutating breaker state.
3. **Preventing wrong semantic cache answers:** Cache entries are scoped by `(team_id, model_key)` and TTL (`cache_ttl_seconds`). PII is redacted before embedding and storage. Requests with `stream: true`, `tools`, `temperature > 0`, `tool` messages, or `X-Tomato-Chaos` bypass the cache completely. Hits require cosine similarity >= `cache_similarity_threshold` (default `0.90`).
4. **What breaks first at 10x traffic:**
   - First: Postgres connection pool and `semantic_cache` / `traces` write-and-scan load (currently `traces` is unpartitioned and `semantic_cache` uses an exact cosine distance scan). Move traces to ClickHouse or partitioned Postgres, and add an HNSW index or dedicated vector store (Qdrant) for the cache.
   - Second: per-request auth/team DB lookup on the gateway hot path (`authenticate_key` queries Postgres today). Cache `(key_hash -> team policy/limits)` in Redis with a short TTL.
   - Third: single-process in-memory circuit breaker state and cache hit/miss counters when running multiple gateway replicas. Share breaker state in Redis.
