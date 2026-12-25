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

## Test Access and Live Endpoints

- **Gateway:** `https://gateway.karthikbhandary.com`
- **Control Plane:** `https://control.karthikbhandary.com`
- **Dashboard:** Streamlit Community Cloud (no separate user login; uses the Control Plane API directly).

Mint a test API key against the deployed or local Control Plane:

```bash
curl -s -X POST https://control.karthikbhandary.com/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 60, "budget_inr": 500, "blocked_topics": ["competitor pricing"]}'
```

## Feature Status

| Requirement | Status | Notes |
|---|---|---|
| M1 Gateway (streaming + tool calls, >=2 providers) | Done | `openrouter` and `groq` behind `POST /v1/chat/completions` with per-team keys |
| M2 Routing and resilience | Done | Policies (`cheapest`, `fastest`, `best quality`), retries with backoff, circuit breaker, `X-Tomato-Chaos` verified live failing over from `openrouter` to `groq` |
| M3 Budgets and rate limits | Done | Redis sliding-window RPM (`429` + `Retry-After`), INR/token budgets, exact provider token accounting |
| M4 Semantic cache | Done | Per-team `pgvector` cache with configurable threshold/TTL, safe bypass rules, and hit-rate metric |
| M5 Guardrails | Done | Email, Aadhaar, PAN, and phone redaction; blocked topics; JSON-schema validation with 1 repair retry |
| M6 Prompt registry and evals | Done | Versioned `{{var}}` prompts, zero-deploy promotion, eval datasets, background comparison runner |
| M7 Observability | Done | Async Redis Streams -> Postgres trace pipeline, `/api/traces`, `/api/metrics` (p50/p95, error rate, spend by team), Streamlit dashboard |
| M8 Reference agent | Done | Refund-resolution agent (`agent/refund_agent.py`) calling the gateway only over mock Postgres `orders` |
| G1 Admin UI | Done | Streamlit dashboard (`Overview`, `Teams and keys`, `Prompts and evals`) |
| G2 Load test | Done | 50 concurrent SSE streams: p50 `32.12 ms`, p95 `52.55 ms` (see below) |
| G3 Shadow traffic | Not built | Out of scope for the 5-day build |
| Bonus (MCP, A/B, Hindi PII) | Not built | Listed as next steps |

## AI Usage Log

Built with Antigravity (Gemini) as an AI pair programmer across the 5-day plan:

- **Day 1:** Scaffolded the monorepo, `uv` setup, Docker Compose, Postgres+`pgvector` schema, gateway (`POST /v1/chat/completions`), control plane, and `/api/eval/*` hooks; fixed a streaming error-handling bug where upstream `429`s closed SSE early.
- **Day 2:** Implemented routing policies, circuit breaker, jittered retries/backoff, `X-Tomato-Chaos`, Redis sliding-window RPM limits, token/INR accounting, and `tests/test_day2.py`.
- **Day 3:** Implemented PII redaction (email, Aadhaar, PAN, phone), blocked-topic enforcement, JSON-schema repair retry, per-team `pgvector` semantic cache, and `tests/test_day3.py`.
- **Day 4:** Implemented async tracing (`gateway -> Redis Stream -> trace_worker -> Postgres`), prompt registry with zero-deploy promotion, `workers/eval_runner.py`, Streamlit dashboard (`clickhouse` dark theme), and `tests/test_day4.py`.
- **Day 5:** Implemented the refund-resolution agent (`agent/refund_agent.py`), 50-stream load test (`loadtest/load_test.py`), `tests/test_day5.py`, `ARCHITECTURE.md`, and Railway + Cloudflare DNS + Streamlit Cloud deployment setup. All tests and live endpoints were run and verified manually.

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
