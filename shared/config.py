from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+asyncpg://tomato:tomato@localhost:5432/tomato"
    redis_url: str = "redis://localhost:6379/0"

    enable_eval_hooks: bool = True

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_default_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_fallback_model: str = "google/gemma-3-27b-it:free"

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_default_model: str = "llama-3.3-70b-versatile"

    usd_to_inr: float = 84.0
    upstream_timeout_seconds: float = 30.0

    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.90
    cache_ttl_seconds: int = 3600

    trace_stream_key: str = "tomato:traces"
    gateway_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
