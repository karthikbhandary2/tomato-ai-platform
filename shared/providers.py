from dataclasses import dataclass

from shared.config import get_settings


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    default_model: str
    fallback_model: str
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    cost_rank: int = 1
    speed_rank: int = 2
    quality_rank: int = 2
    extra_headers: dict[str, str] | None = None


def get_providers() -> list[ProviderConfig]:
    """Return configured providers; setting GROQ_API_KEY adds Groq as a fallback."""
    settings = get_settings()
    providers = [
        ProviderConfig(
            name="openrouter",
            base_url=settings.openrouter_base_url.rstrip("/"),
            api_key=settings.openrouter_api_key,
            default_model=settings.openrouter_default_model,
            fallback_model=settings.openrouter_fallback_model,
            cost_rank=1,
            speed_rank=2,
            quality_rank=1,
            extra_headers={"X-Title": "Tomato AI Platform"},
        )
    ]

    if settings.groq_api_key:
        providers.append(
            ProviderConfig(
                name="groq",
                base_url=settings.groq_base_url.rstrip("/"),
                api_key=settings.groq_api_key,
                default_model=settings.groq_default_model,
                fallback_model=settings.groq_default_model,
                input_cost_per_1m_usd=0.59,
                output_cost_per_1m_usd=0.79,
                cost_rank=2,
                speed_rank=1,
                quality_rank=2,
            )
        )

    return providers


def list_provider_names() -> list[str]:
    return [p.name for p in get_providers()]


def get_provider(name: str) -> ProviderConfig | None:
    for provider in get_providers():
        if provider.name == name:
            return provider
    return None


def estimate_cost_inr(provider: ProviderConfig, prompt_tokens: int, completion_tokens: int) -> float:
    usd_to_inr = get_settings().usd_to_inr
    cost_usd = (
        (prompt_tokens / 1_000_000.0) * provider.input_cost_per_1m_usd
        + (completion_tokens / 1_000_000.0) * provider.output_cost_per_1m_usd
    )
    return round(cost_usd * usd_to_inr, 6)
