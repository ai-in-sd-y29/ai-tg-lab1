"""Проверяемые контракты маршрутизации и передачи данных."""

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, field_validator

from app.lab2_models import (
    Place,
    ScheduleResult,
    StrictModel,
    WeatherResult,
    WeekResult,
    timezone_name,
)
from app.materials import MaterialsResult

Target = Literal["schedule", "knowledge", "lifestyle", "clarify", "dialogue"]


class RouteDecision(StrictModel):
    target: Target
    reason: str = Field(min_length=1, max_length=300)
    confidence: float = Field(ge=0, le=1)


class AgentRequest(StrictModel):
    request_id: UUID
    trace_id: UUID
    actor_id: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=4096)
    intent: Literal["user_query", "daily_briefing"]
    occurred_at: AwareDatetime
    timezone: str
    city: Place | None = None

    @field_validator("timezone")
    @classmethod
    def known_zone(cls, value):
        timezone_name(value)
        return value


class EmptyFacts(StrictModel):
    kind: Literal["empty"] = "empty"


class ScheduleFacts(StrictModel):
    kind: Literal["schedule"] = "schedule"
    schedule: ScheduleResult | WeekResult


class KnowledgeFacts(StrictModel):
    kind: Literal["knowledge"] = "knowledge"
    materials: MaterialsResult


class WeatherFacts(StrictModel):
    kind: Literal["weather"] = "weather"
    weather: WeatherResult


class AgentResult(StrictModel):
    status: Literal["success", "needs_clarification", "not_found", "failed", "pending_confirmation"]
    message: str = Field(min_length=1, max_length=24000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    facts: ScheduleFacts | KnowledgeFacts | WeatherFacts | EmptyFacts = Field(discriminator="kind")
    used_tools: list[Literal["get_schedule", "add_reminder", "search_materials", "get_weather"]]
    error_code: Literal["invalid_result", "unavailable", "timeout", "denied"] | None = None
    action_id: UUID | None = None
