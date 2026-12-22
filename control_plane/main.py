import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.config import get_settings
from shared.db import get_db, init_db
from shared.models import ApiKey, Team
from shared.providers import list_provider_names
from shared.schemas import EvalProvidersResponse, EvalTeamCreateRequest, EvalTeamCreateResponse
from shared.security import generate_api_key

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="Tomato AI Platform: Control Plane", version="0.1.0", lifespan=lifespan)


def _require_eval_hooks() -> None:
    if not settings.enable_eval_hooks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval hooks are disabled")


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
    api_key = ApiKey(
        team_id=team.id,
        key_prefix=key_prefix,
        key_hash=key_hash,
        rpm_limit=payload.rpm,
    )
    db.add(api_key)
    await db.commit()

    return EvalTeamCreateResponse(api_key=plaintext_key, team_id=team.id, name=team.name)


@app.get("/api/eval/providers", response_model=EvalProvidersResponse)
async def get_eval_providers() -> EvalProvidersResponse:
    _require_eval_hooks()
    return EvalProvidersResponse(providers=list_provider_names())


@app.get("/api/teams")
async def list_teams(db: AsyncSession = Depends(get_db)) -> list[dict]:
    result = await db.execute(select(Team).order_by(Team.created_at.desc()))
    teams = result.scalars().all()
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
