
from backend.schemas.agent_state import (
    AgentState
)

from backend.services.structured_llm_service import (
    classify_route
)

from backend.services.sql_templates import (
    match_sql_template
)


VALID_ROUTES = {
    "SQL",
    "FORECAST",
    "RCA",
    "RAG",
    "UNKNOWN"
}


def router_node(state: AgentState):

    question = state["question"].strip()

    # Fast routing for recognized KPI questions.
    if match_sql_template(question) is not None:

        return {
            "route": "SQL"
        }

    try:

        response = classify_route(question)

        route = response["data"]["route"]

        if route not in VALID_ROUTES:
            route = "UNKNOWN"

        return {
            "route": route
        }

    except Exception as exc:

        return {
            "route": "UNKNOWN",
            "error": str(exc)
        }


def select_next_node(state: AgentState):

    return state.get("route", "UNKNOWN")
