
from datetime import date

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    target_date: date | None = None

    horizon_days: int = Field(
        default=7,
        ge=1,
        le=30
    )
