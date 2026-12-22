from dataclasses import dataclass

from shared.providers import ProviderConfig


@dataclass(frozen=True)
class RouteCandidate:
    provider: ProviderConfig
    model: str


def parse_chaos_failed_provider(header_value: str | None) -> str | None:
    """Parse X-Tomato-Chaos: fail-provider=<name>."""
    if not header_value:
        return None
    for part in header_value.split(","):
        key, sep, value = part.strip().partition("=")
        if sep and key.strip().lower() == "fail-provider" and value.strip():
            return value.strip().lower()
    return None


def _sort_key(provider: ProviderConfig, policy: str) -> tuple[int, str]:
    normalized = (policy or "cheapest").strip().lower().replace("_", " ")
    if normalized == "fastest":
        return (provider.speed_rank, provider.name)
    if normalized in {"best quality", "quality"}:
        return (provider.quality_rank, provider.name)
    return (provider.cost_rank, provider.name)


def build_route_candidates(
    providers: list[ProviderConfig],
    policy: str,
    requested_model: str,
) -> list[RouteCandidate]:
    """Return ordered (provider, model) candidates for a request."""
    ordered = sorted((p for p in providers if p.api_key), key=lambda p: _sort_key(p, policy))
    candidates: list[RouteCandidate] = []
    seen: set[tuple[str, str]] = set()

    def add(provider: ProviderConfig, model: str) -> None:
        key = (provider.name, model)
        if model and key not in seen:
            seen.add(key)
            candidates.append(RouteCandidate(provider=provider, model=model))

    known_models = {m for p in ordered for m in (p.default_model, p.fallback_model) if m}
    if requested_model and requested_model != "auto" and requested_model in known_models:
        for provider in ordered:
            if requested_model in (provider.default_model, provider.fallback_model):
                add(provider, requested_model)

    for provider in ordered:
        add(provider, provider.default_model)
        if provider.fallback_model != provider.default_model:
            add(provider, provider.fallback_model)

    return candidates
