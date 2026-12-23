from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None


class EvalTeamCreateRequest(BaseModel):
    name: str | None = None
    rpm: int = Field(default=60, ge=1, le=10000)
    budget_inr: float = Field(default=1000.0, ge=0.0)
    blocked_topics: list[str] = Field(default_factory=list)
    routing_policy: str = "cheapest"


class EvalTeamCreateResponse(BaseModel):
    api_key: str
    team_id: str
    name: str


class EvalProvidersResponse(BaseModel):
    providers: list[str]
