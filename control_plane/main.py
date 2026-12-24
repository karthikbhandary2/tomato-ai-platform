import math
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from shared.config import get_settings
from shared.db import get_db, init_db
from shared.models import ApiKey, EvalDataset, EvalRun, PromptVersion, Team, Trace
from shared.prompts import extract_variables
from shared.providers import list_provider_names
from shared.schemas import EvalProvidersResponse, EvalTeamCreateRequest, EvalTeamCreateResponse
from shared.security import generate_api_key

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="Tomato AI Platform: Control Plane", version="0.4.0", lifespan=lifespan)


def _require_eval_hooks() -> None:
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval hooks are disabled")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


class TeamUpdateRequest(BaseModel):
    routing_policy: str | None = None
    rpm_limit: int | None = Field(default=None, ge=1, le=10000)
    budget_inr: float | None = Field(default=None, ge=0.0)
    budget_tokens: int | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None
    is_active: bool | None = None


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    template: str = Field(min_length=1)
    activate: bool = False


class EvalDatasetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    cases: list[dict[str, Any]] = Field(min_length=1)


class EvalRunCreateRequest(BaseModel):
    dataset_id: str
    prompt_name: str
    prompt_versions: list[int] = Field(min_length=1)
    models: list[str] = Field(min_length=1)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "control_plane"}


@app.post("/api/eval/team", response_model=EvalTeamCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_eval_team(
    payload: EvalTeamCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> EvalTeamCreateResponse:
    _require_eval_hooks()

    team_name = payload.name or f"eval-{uuid.uuid4().hex[:8]}"
    team = Team(
        name=team_name,
        routing_policy=payload.routing_policy,
        rpm_limit=payload.rpm,
        budget_inr=payload.budget_inr,
        blocked_topics=payload.blocked_topics,
    )
    db.add(team)
    await db.flush()

    plaintext_key, key_prefix, key_hash = generate_api_key()
    db.add(ApiKey(team_id=team.id, key_prefix=key_prefix, key_hash=key_hash, rpm_limit=payload.rpm))
    await db.commit()

    return EvalTeamCreateResponse(api_key=plaintext_key, team_id=team.id, name=team.name)


@app.get("/api/eval/providers", response_model=EvalProvidersResponse)
async def get_eval_providers() -> EvalProvidersResponse:
    _require_eval_hooks()
    return EvalProvidersResponse(providers=list_provider_names())


@app.get("/api/teams")
async def list_teams(db: AsyncSession = Depends(get_db)) -> list[dict]:
    teams = (await db.execute(select(Team).order_by(Team.created_at.desc()))).scalars().all()
    return [
        {
            "id": t.id,
            "name": t.name,
            "routing_policy": t.routing_policy,
            "rpm_limit": t.rpm_limit,
            "budget_inr": t.budget_inr,
            "spent_inr": t.spent_inr,
            "budget_tokens": t.budget_tokens,
            "tokens_used": t.tokens_used,
            "blocked_topics": t.blocked_topics,
            "is_active": t.is_active,
            "created_at": t.created_at.isoformat(),
        }
        for t in teams
    ]


@app.post("/api/teams", status_code=status.HTTP_201_CREATED)
async def create_team(payload: EvalTeamCreateRequest, db: AsyncSession = Depends(get_db)) -> dict:
    team_name = payload.name or f"team-{uuid.uuid4().hex[:8]}"
    existing = (await db.execute(select(Team).where(Team.name == team_name))).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Team '{team_name}' already exists")

    team = Team(
        name=team_name,
        routing_policy=payload.routing_policy,
        rpm_limit=payload.rpm,
        budget_inr=payload.budget_inr,
        blocked_topics=payload.blocked_topics,
    )
    db.add(team)
    await db.flush()

    plaintext_key, key_prefix, key_hash = generate_api_key()
    db.add(ApiKey(team_id=team.id, key_prefix=key_prefix, key_hash=key_hash, rpm_limit=payload.rpm))
    await db.commit()
    return {"team_id": team.id, "name": team.name, "api_key": plaintext_key}


@app.patch("/api/teams/{team_id}")
async def update_team(team_id: str, payload: TeamUpdateRequest, db: AsyncSession = Depends(get_db)) -> dict:
    team = (await db.execute(select(Team).where(Team.id == team_id))).scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Team not found")
    for field, value in payload.model_dump(exclude_none=True).items():
        setattr(team, field, value)
    await db.commit()
    return {"id": team.id, "name": team.name, "routing_policy": team.routing_policy, "rpm_limit": team.rpm_limit}


@app.post("/api/prompts", status_code=status.HTTP_201_CREATED)
async def create_prompt_version(payload: PromptCreateRequest, db: AsyncSession = Depends(get_db)) -> dict:
    max_version = (
        await db.execute(select(func.max(PromptVersion.version)).where(PromptVersion.name == payload.name))
    ).scalar_one_or_none()
    next_version = (max_version or 0) + 1

    if payload.activate:
        await db.execute(
            update(PromptVersion).where(PromptVersion.name == payload.name).values(is_active=False)
        )

    prompt = PromptVersion(
        name=payload.name,
        version=next_version,
        template=payload.template,
        variables=extract_variables(payload.template),
        is_active=payload.activate or next_version == 1,
    )
    db.add(prompt)
    await db.commit()
    return {
        "id": prompt.id,
        "name": prompt.name,
        "version": prompt.version,
        "variables": prompt.variables,
        "is_active": prompt.is_active,
    }


@app.get("/api/prompts")
async def list_prompts(name: str | None = None, db: AsyncSession = Depends(get_db)) -> list[dict]:
    stmt = select(PromptVersion).order_by(PromptVersion.name.asc(), PromptVersion.version.desc())
    if name:
        stmt = stmt.where(PromptVersion.name == name)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "id": p.id,
            "name": p.name,
            "version": p.version,
            "template": p.template,
            "variables": p.variables,
            "is_active": p.is_active,
            "created_at": p.created_at.isoformat(),
        }
        for p in rows
    ]


@app.get("/api/prompts/{name}/active")
async def get_active_prompt(name: str, db: AsyncSession = Depends(get_db)) -> dict:
    prompt = (
        await db.execute(
            select(PromptVersion).where(PromptVersion.name == name, PromptVersion.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Active prompt not found")
    return {
        "id": prompt.id,
        "name": prompt.name,
        "version": prompt.version,
        "template": prompt.template,
        "variables": prompt.variables,
        "is_active": prompt.is_active,
    }


@app.post("/api/prompts/{name}/promote/{version}")
async def promote_prompt(name: str, version: int, db: AsyncSession = Depends(get_db)) -> dict:
    target = (
        await db.execute(
            select(PromptVersion).where(PromptVersion.name == name, PromptVersion.version == version)
        )
    ).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt version not found")

    await db.execute(update(PromptVersion).where(PromptVersion.name == name).values(is_active=False))
    target.is_active = True
    await db.commit()
    return {"name": name, "active_version": version}


@app.post("/api/evals/datasets", status_code=status.HTTP_201_CREATED)
async def create_eval_dataset(payload: EvalDatasetCreateRequest, db: AsyncSession = Depends(get_db)) -> dict:
    existing = (await db.execute(select(EvalDataset).where(EvalDataset.name == payload.name))).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Dataset name already exists")
    ds = EvalDataset(name=payload.name, cases=payload.cases)
    db.add(ds)
    await db.commit()
    return {"id": ds.id, "name": ds.name, "cases": len(ds.cases)}


@app.get("/api/evals/datasets")
async def list_eval_datasets(db: AsyncSession = Depends(get_db)) -> list[dict]:
    rows = (await db.execute(select(EvalDataset).order_by(EvalDataset.created_at.desc()))).scalars().all()
    return [
        {"id": d.id, "name": d.name, "cases": d.cases, "case_count": len(d.cases), "created_at": d.created_at.isoformat()}
        for d in rows
    ]


@app.post("/api/evals/runs", status_code=status.HTTP_201_CREATED)
async def create_eval_run(payload: EvalRunCreateRequest, db: AsyncSession = Depends(get_db)) -> dict:
    ds = (await db.execute(select(EvalDataset).where(EvalDataset.id == payload.dataset_id))).scalar_one_or_none()
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval dataset not found")
    run = EvalRun(
        dataset_id=payload.dataset_id,
        prompt_name=payload.prompt_name,
        prompt_versions=payload.prompt_versions,
        models=payload.models,
        status="pending",
    )
    db.add(run)
    await db.commit()
    return {"id": run.id, "status": run.status}


@app.get("/api/evals/runs")
async def list_eval_runs(db: AsyncSession = Depends(get_db)) -> list[dict]:
    rows = (await db.execute(select(EvalRun).order_by(EvalRun.created_at.desc()))).scalars().all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "prompt_name": r.prompt_name,
            "prompt_versions": r.prompt_versions,
            "models": r.models,
            "status": r.status,
            "results": r.results,
            "created_at": r.created_at.isoformat(),
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in rows
    ]


@app.get("/api/traces")
async def list_traces(
    team_id: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    stmt = select(Trace).order_by(Trace.created_at.desc()).limit(limit)
    if team_id:
        stmt = stmt.where(Trace.team_id == team_id)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "id": tr.id,
            "team_id": tr.team_id,
            "route_policy": tr.route_policy,
            "requested_model": tr.requested_model,
            "provider": tr.provider,
            "model": tr.model,
            "prompt_tokens": tr.prompt_tokens,
            "completion_tokens": tr.completion_tokens,
            "cost_inr": tr.cost_inr,
            "latency_ms": tr.latency_ms,
            "status_code": tr.status_code,
            "cache_hit": tr.cache_hit,
            "fallback_used": tr.fallback_used,
            "pii_redacted_count": tr.pii_redacted_count,
            "error_type": tr.error_type,
            "created_at": tr.created_at.isoformat(),
        }
        for tr in rows
    ]


@app.get("/api/metrics")
async def get_metrics(db: AsyncSession = Depends(get_db)) -> dict:
    traces = (await db.execute(select(Trace).order_by(Trace.created_at.desc()).limit(5000))).scalars().all()
    teams = (await db.execute(select(Team))).scalars().all()
    team_names = {t.id: t.name for t in teams}

    total = len(traces)
    latencies = [t.latency_ms for t in traces]
    errors = sum(1 for t in traces if t.status_code >= 400)
    cache_hits = sum(1 for t in traces if t.cache_hit)
    fallbacks = sum(1 for t in traces if t.fallback_used)
    spend_by_team: dict[str, float] = {}
    tokens_by_team: dict[str, int] = {}

    for tr in traces:
        name = team_names.get(tr.team_id, tr.team_id[:8])
        spend_by_team[name] = round(spend_by_team.get(name, 0.0) + tr.cost_inr, 6)
        tokens_by_team[name] = tokens_by_team.get(name, 0) + tr.prompt_tokens + tr.completion_tokens

    return {
        "total_requests": total,
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "error_rate": round(errors / total, 4) if total else 0.0,
        "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
        "fallback_rate": round(fallbacks / total, 4) if total else 0.0,
        "total_spend_inr": round(sum(t.cost_inr for t in traces), 6),
        "total_tokens": sum(t.prompt_tokens + t.completion_tokens for t in traces),
        "spend_by_team": [{"team": k, "spend_inr": v, "tokens": tokens_by_team.get(k, 0)} for k, v in spend_by_team.items()],
    }
