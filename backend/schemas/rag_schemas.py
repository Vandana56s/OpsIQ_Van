
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class RAGEvidenceSelection(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    answerable: bool

    source_ids: list[str] = Field(
        max_length=3
    )

class RAGSourceReview(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    supports_answer: bool
