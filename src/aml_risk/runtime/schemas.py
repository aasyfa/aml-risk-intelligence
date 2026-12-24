from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RecordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record: dict[str, Any] = Field(
        ...,
        description="One prepared transaction or account record.",
    )


class ExplanationRequest(RecordRequest):
    limit: int = Field(default=12, ge=1, le=30)
