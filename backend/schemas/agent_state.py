
from typing import TypedDict, Any, Literal


class AgentState(TypedDict, total=False):

    question: str

    route: Literal[
        "SQL",
        "FORECAST",
        "RCA",
        "RAG",
        "UNKNOWN"
    ]

    target_date: str

    horizon_days: int

    result: dict[str, Any]

    answer: str

    status: str

    error: str | None
