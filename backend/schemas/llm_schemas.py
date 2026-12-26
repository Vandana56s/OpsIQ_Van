from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class StrictResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

class AgentRoute(str, Enum):

    SQL = "SQL"

    FORECAST = "FORECAST"

    RCA = "RCA"

    RAG = "RAG"

    UNKNOWN = "UNKNOWN"


class RoutingResponse(StrictResponse):

    route: AgentRoute
class GMVContributor(str, Enum):

    DELIVERED_ORDER_VOLUME = (
        "delivered_order_volume"
    )

    AVERAGE_ORDER_VALUE = (
        "average_order_value"
    )


class ContributorResponse(StrictResponse):

    contributor: GMVContributor

class SQLResponse(StrictResponse):

    sql: str = Field(
        min_length=1,
        max_length=4000
    )

class MetricDirection(str, Enum):

    INCREASE = "increase"

    DECREASE = "decrease"

    STABLE = "stable"

    UNKNOWN = "unknown"


class MetricResponse(StrictResponse):

    metric: str = Field(
        min_length=1,
        max_length=100
    )

    direction: MetricDirection

class EvidenceSelectionResponse(StrictResponse):

    evidence_ids: list[str] = Field(
        max_length=10
    )

    insufficient_evidence: bool

