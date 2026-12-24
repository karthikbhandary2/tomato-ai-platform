import asyncio
import logging
import time
from datetime import datetime, timezone

import httpx
from sqlalchemy import select

from shared.config import get_settings
from shared.db import AsyncSessionLocal
from shared.models import ApiKey, EvalDataset, EvalRun, PromptVersion, Team
from shared.prompts import render_prompt
from shared.providers import estimate_cost_inr, get_providers
from shared.security import generate_api_key

logger = logging.getLogger("tomato.eval_runner")


def _score_accuracy(actual: str, expected: str) -> float:
    expected_norm = expected.strip().lower()
    actual_norm = actual.strip().lower()
    if not expected_norm:
        return 1.0
    return 1.0 if expected_norm in actual_norm else 0.0


async def _ensure_eval_api_key() -> str:
    async with AsyncSessionLocal() as session:
        team = (await session.execute(select(Team).where(Team.name == "eval-runner"))).scalar_one_or_none()
        if team is None:
            team = Team(name="eval-runner", routing_policy="cheapest", rpm_limit=300, budget_inr=5000.0)
            session.add(team)
            await session.flush()
        plaintext, prefix, key_hash = generate_api_key()
        session.add(ApiKey(team_id=team.id, key_prefix=prefix, key_hash=key_hash, rpm_limit=300))
        await session.commit()
        return plaintext


async def run_eval_job(run_id: str) -> None:
    """Execute one eval run comparing prompt versions across models via the gateway."""
    settings = get_settings()
    async with AsyncSessionLocal() as session:
        run = (await session.execute(select(EvalRun).where(EvalRun.id == run_id))).scalar_one_or_none()
        if run is None:
            return
        dataset = (await session.execute(select(EvalDataset).where(EvalDataset.id == run.dataset_id))).scalar_one_or_none()
        if dataset is None:
            run.status = "failed"
            await session.commit()
            return
        prompts = (
            await session.execute(
                select(PromptVersion).where(
                    PromptVersion.name == run.prompt_name,
                    PromptVersion.version.in_(run.prompt_versions),
                )
            )
        ).scalars().all()
        prompt_map = {p.version: p for p in prompts}
        run.status = "running"
        await session.commit()

    api_key = await _ensure_eval_api_key()
    providers = {p.name: p for p in get_providers()}
    default_provider = next(iter(providers.values()), None)
    results: list[dict] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for version in run.prompt_versions:
            prompt = prompt_map.get(version)
            if prompt is None:
                continue
            for model in run.models:
                accuracies: list[float] = []
                latencies: list[float] = []
                costs: list[float] = []
                errors = 0

                for case in dataset.cases:
                    rendered = render_prompt(prompt.template, case.get("variables", {}))
                    expected = str(case.get("expected", ""))
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post(
                            f"{settings.gateway_url.rstrip('/')}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={
                                "model": model,
                                "temperature": 0,
                                "messages": [{"role": "user", "content": rendered}],
                            },
                        )
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        if resp.status_code >= 400:
                            errors += 1
                            accuracies.append(0.0)
                            latencies.append(latency_ms)
                            costs.append(0.0)
                            continue
                        body = resp.json()
                        content = body.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
                        usage = body.get("usage") or {}
                        pt = int(usage.get("prompt_tokens", 0))
                        ct = int(usage.get("completion_tokens", 0))
                        provider_name = resp.headers.get("X-Tomato-Provider", "")
                        provider = providers.get(provider_name) or default_provider
                        cost = estimate_cost_inr(provider, pt, ct) if provider else 0.0

                        accuracies.append(_score_accuracy(content, expected))
                        latencies.append(latency_ms)
                        costs.append(cost)
                    except Exception:
                        errors += 1
                        accuracies.append(0.0)
                        latencies.append((time.perf_counter() - t0) * 1000.0)
                        costs.append(0.0)

                n = len(dataset.cases) or 1
                results.append(
                    {
                        "prompt_version": version,
                        "model": model,
                        "cases": len(dataset.cases),
                        "errors": errors,
                        "accuracy": round(sum(accuracies) / n, 4),
                        "avg_latency_ms": round(sum(latencies) / n, 2),
                        "total_cost_inr": round(sum(costs), 6),
                    }
                )

    async with AsyncSessionLocal() as session:
        run = (await session.execute(select(EvalRun).where(EvalRun.id == run_id))).scalar_one_or_none()
        if run is not None:
            run.status = "completed"
            run.results = results
            run.completed_at = datetime.now(timezone.utc)
            await session.commit()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Eval runner polling for pending eval runs")
    while True:
        async with AsyncSessionLocal() as session:
            pending = (
                await session.execute(select(EvalRun.id).where(EvalRun.status == "pending").order_by(EvalRun.created_at.asc()))
            ).scalars().all()
        for run_id in pending:
            logger.info("Starting eval run %s", run_id)
            await run_eval_job(run_id)
        await asyncio.sleep(2.0)


if __name__ == "__main__":
    asyncio.run(main())
