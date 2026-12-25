# Tomato AI Platform Architecture

This document describes the implemented services, request lifecycle, data stores, failure handling, and scaling limits of the Tomato AI Platform.

## System Overview

```mermaid
flowchart LR
    Client["Product Teams / Eval Harness"] --> GW["Gateway (:8000)\nFastAPI + httpx"]
    Agent["Refund Agent\n(openai SDK)"] --> GW
    EvalRunner["Eval Runner\nworkers/eval_runner.py"] --> GW

    UI["Admin Dashboard (:8501)\nStreamlit + Plotly"] --> CP["Control Plane (:8001)\nFastAPI + SQLAlchemy"]

    GW --> Redis["Redis 7\nRPM Limits + Trace Stream"]
    GW --> PG["PostgreSQL 16 + pgvector\nTeams, Keys, Cache, Traces,\nPrompts, Evals, Orders"]
    GW --> Providers["LLM Providers\nOpenRouter (+ optional Groq)"]

    Redis -- "XREADGROUP tomato:traces" --> TraceWorker["Trace Worker\nworkers/trace_worker.py"]
    TraceWorker --> PG

    CP --> PG
    EvalRunner --> PG
    Agent --> PG
```

## Services

| Component | Entry point | Port | Responsibility |
|---|---|---|---|
| Gateway (data plane) | `gateway/main.py` | `8000` | `POST /v1/chat/completions` (streaming SSE and tool calls), auth, RPM/budget limits, guardrails, semantic cache, routing, circuit breaker, chaos hook, async trace emission. |
| Control plane | `control_plane/main.py` | `8001` | CRUD for teams and API keys, prompt registry with zero-deploy promotion, eval datasets/runs, trace query and metrics APIs, and `/api/eval/*` hooks gated by `ENABLE_EVAL_HOOKS`. |
| Trace worker | `workers/trace_worker.py` | N/A | Consumes Redis Stream `tomato:traces` using consumer group `trace_writers` and batch-inserts `Trace` rows into Postgres. |
| Eval runner | `workers/eval_runner.py` | N/A | Polls pending `eval_runs`, renders prompt templates, calls the gateway across configured prompt versions and models, and stores accuracy, average latency, and INR cost. |
| Admin dashboard | `ui/app.py` | `8501` | Streamlit UI with sidebar navigation (`Overview`, `Teams and keys`, `Prompts and evals`). Uses ClickHouse dark telemetry tokens. |
| Reference agent | `agent/refund_agent.py` | CLI | Refund-resolution agent using `AsyncOpenAI` pointed exclusively at the gateway, with `lookup_order` and `issue_refund` tools over the `orders` table. |

## Gateway Request Lifecycle

### Synchronous hot path

1. **Authentication (`gateway/auth.py`):** Hash the `Authorization: Bearer` token with SHA-256 and load `(ApiKey, Team)` from Postgres. Invalid or inactive keys return `401`.
2. **Rate limiting (`gateway/limits.py`):** Atomic Redis sliding-window check (`ratelimit:{key_id}`, 60-second sorted set). Exceeding RPM returns `429` with `Retry-After`.
3. **Budget check (`gateway/limits.py`):** Reject requests with `429 budget_exceeded` when `spent_inr >= budget_inr` (if `budget_inr > 0`) or `tokens_used >= budget_tokens` (if configured).
4. **Blocked topics (`gateway/guardrails.py`):** Case-insensitive scan of user and system messages against `team.blocked_topics`. Matches return `400 policy_violation`.
5. **PII redaction (`gateway/guardrails.py`):** Redacts email, Aadhaar (12 digits, matched before phone), PAN, and Indian phone numbers before cache lookup, upstream calls, and logging. Reports count via `X-Tomato-PII-Redacted`.
6. **Semantic cache (`gateway/cache.py`):** Runs only for deterministic, non-streaming, non-tool requests without `X-Tomato-Chaos`. Uses a local L2-normalized token+trigram hash embedding (`VECTOR(128)`) isolated by `(team_id, model_key)` and `expires_at`. Hits return immediately with `X-Tomato-Cache: hit`.
7. **Routing and upstream call (`gateway/router.py`, `gateway/upstream.py`):**
   - Orders configured providers by team policy (`cheapest`, `fastest`, `best quality`). Unknown models and `"auto"` route by policy.
   - `X-Tomato-Chaos: fail-provider=<name>` skips that provider for the current request without mutating circuit breaker state.
   - Retries transient failures (`429`, `5xx`, timeout, transport error) up to 1 retry with jittered exponential backoff before falling back to the next candidate.
   - For streaming requests, opens the upstream HTTP response before sending SSE headers so `4xx`/`5xx` responses return clean JSON instead of a truncated stream.
8. **Usage accounting (`gateway/limits.py`):** Reads exact `prompt_tokens` and `completion_tokens` from the provider response (or injects `stream_options: {"include_usage": true}` for SSE) and updates `teams.tokens_used` and `teams.spent_inr` atomically.
9. **JSON-schema validation (`gateway/guardrails.py`):** For non-streaming requests with `response_format.type == "json_schema"`, validates output against the schema and runs at most 1 automatic repair retry on failure (`X-Tomato-Schema-Repair: true`).
10. **Cache write:** Stores valid, cache-eligible `200` responses in `semantic_cache` with `expires_at = now() + cache_ttl_seconds`.

### Asynchronous path

After the hot path completes (or returns an error), `gateway/main.py` schedules `asyncio.create_task(enqueue_trace(...))`. `gateway/tracing.py` calls Redis `XADD` on `tomato:traces` (`maxlen=10000`, approximate) and logs/swallows any failure so tracing never blocks or breaks a request. `workers/trace_worker.py` reads batches with `XREADGROUP`, writes to Postgres `traces`, and acknowledges message IDs with `XACK`.

## Circuit Breaker State Machine

Implemented in `gateway/circuit_breaker.py` (in-memory per provider, `failure_threshold=3`, `recovery_timeout=30.0s`):

```mermaid
stateDiagram-v2
    [*] --> closed
    closed --> open: 3 consecutive retryable failures
    open --> half_open: recovery_timeout (30s) elapsed
    half_open --> closed: probe succeeds
    half_open --> open: probe fails
```

- Retryable failures: `429`, `5xx`, `httpx.TimeoutException`, and `httpx.TransportError`.
- Client `4xx` errors (except `429`) do not trip the breaker.
- `X-Tomato-Chaos` skips the provider for that single request without tripping the breaker.

## Data Model (PostgreSQL + pgvector)

Defined in `shared/models.py` and initialized via `init_db()` in `shared/db.py`:

- `teams`: routing policy, `rpm_limit`, `budget_inr`, `spent_inr`, `budget_tokens`, `tokens_used`, `blocked_topics` (JSONB), `is_active`.
- `api_keys`: `team_id` FK, `key_prefix`, unique SHA-256 `key_hash`, optional per-key `rpm_limit`, `is_active`. Plaintext keys are never stored.
- `semantic_cache`: `team_id` FK, `model_key`, redacted `prompt_text`, `embedding` (`VECTOR(128)`), `response_json` (JSONB), `expires_at`.
- `traces`: `team_id` FK, `route_policy`, `requested_model`, `provider`, `model`, `prompt_tokens`, `completion_tokens`, `cost_inr`, `latency_ms`, `status_code`, `cache_hit`, `fallback_used`, `pii_redacted_count`, `error_type`, `created_at`.
- `prompt_versions`: `name`, `version`, `template`, `variables` (JSONB), `is_active`.
- `eval_datasets`: unique `name`, `cases` (JSONB).
- `eval_runs`: `dataset_id` FK, `prompt_name`, `prompt_versions` (JSONB), `models` (JSONB), `status`, `results` (JSONB), `created_at`, `completed_at`.
- `orders`: mock database for the refund-resolution agent (`order_id`, `customer_name`, `item`, `amount_inr`, `status`, `days_since_delivery`, `refund_status`, `refund_reason`).

## Semantic Cache Safety

To avoid serving wrong or leaked answers:

- **Tenant isolation:** Every query filters by `team_id`.
- **Policy/model scoping:** Every entry is keyed by `f"{request.model}:{team.routing_policy}"`.
- **PII hygiene:** Prompts are redacted before embedding and storage.
- **Unsafe request bypass:** Streaming requests, tool calls, `tool` role messages, `temperature > 0`, and chaos-header requests skip the cache.
- **Freshness and precision:** Hits require `expires_at > now()` and cosine similarity `>= cache_similarity_threshold` (default `0.90`).

## Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Data stores | PostgreSQL 16 + `pgvector` and Redis 7 | Postgres + Qdrant + Kafka + ClickHouse | Keeps local Compose and Railway deployment to 2 data stores while covering control-plane CRUD, vector cache, rate limits, and async trace queueing. |
| Backend language | Python only (`FastAPI`, `httpx`, `Streamlit`) | Go gateway + Next.js UI | Shared schemas and models across gateway, control plane, workers, dashboard, and refund agent; faster to build and maintain in 5 days. |
| ORM | SQLAlchemy async (`asyncpg`) | Raw `asyncpg` SQL | Declarative models, clean joins (`ApiKey -> Team`), and simple `create_all` bootstrap; slightly more overhead on hot-path auth reads. |
| Semantic cache embeddings | Local token+trigram L2-normalized hash (`VECTOR(128)`) | Neural embedding API or `sentence-transformers` | Zero ML image bloat and sub-millisecond latency with no extra network hop; lower paraphrase recall than a neural model, isolated in `embed_text()` for easy swap. |
| Circuit breaker state | In-memory per gateway process | Redis-backed shared state | Zero extra network hop on the hot path; accurate for a single gateway instance, needs Redis sync before horizontal scaling. |
| Admin UI | Streamlit + Plotly (`st.sidebar.radio`) | Next.js + React | 100% Python and quick to ship for internal ops; uses `st.sidebar.radio` so navigating away from **Teams and keys** reruns the page and clears newly created plaintext API keys. |

## Scaling Bottlenecks at 10x Traffic

1. **Postgres writes and scans:** `traces` is a single unpartitioned table and `semantic_cache` performs exact cosine-distance scans. Move traces to partitioned Postgres or ClickHouse, and add an HNSW index on `semantic_cache.embedding` (or move to Qdrant).
2. **Per-request auth lookup:** `gateway/auth.py` hits Postgres on every request. Cache `(key_hash -> team limits and policy)` in Redis with a short TTL and invalidate on team updates.
3. **Process-local gateway state:** Circuit breaker state and cache hit/miss counters live in memory per gateway process. Store shared state in Redis when scaling horizontally to multiple gateway replicas.
4. **Embedding quality:** `gateway/cache.py` currently uses a zero-dependency local token+trigram hash embedder inside `embed_text()`. Swap that single function for a neural embedding model when higher paraphrase recall is needed.
