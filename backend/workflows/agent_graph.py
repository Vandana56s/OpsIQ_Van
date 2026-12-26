
import time

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from backend.schemas.agent_state import (
    AgentState
)

from backend.agents.router import (
    router_node,
    select_next_node
)

from backend.agents.tool_nodes import (
    sql_node,
    forecast_node,
    rca_node,
    rag_node,
    unknown_node
)


def build_agent_graph():

    workflow = StateGraph(AgentState)

    # Register nodes.
    workflow.add_node("router", router_node)

    workflow.add_node("sql", sql_node)

    workflow.add_node("forecast", forecast_node)

    workflow.add_node("rca", rca_node)

    workflow.add_node("rag", rag_node)

    workflow.add_node("unknown", unknown_node)

    # Every question starts at the router.
    workflow.add_edge(START, "router")

    # Select the tool based on the route.
    workflow.add_conditional_edges(
        "router",
        select_next_node,
        {
            "SQL": "sql",
            "FORECAST": "forecast",
            "RCA": "rca",
            "RAG": "rag",
            "UNKNOWN": "unknown"
        }
    )

    # Finish after executing the selected tool.
    for node in [
        "sql",
        "forecast",
        "rca",
        "rag",
        "unknown"
    ]:

        workflow.add_edge(node, END)

    return workflow.compile()


agent_graph = build_agent_graph()


def run_agent(
    question,
    target_date=None,
    horizon_days=7
):

    start = time.perf_counter()

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        raise ValueError(
            "Question cannot be empty."
        )

    if len(question) > 1000:

        raise ValueError(
            "Question is too long."
        )

    if (
        type(horizon_days) is not int
        or not 1 <= horizon_days <= 30
    ):

        raise ValueError(
            "Forecast horizon must be between "
            "1 and 30 days."
        )

    initial_state = {
        "question": question.strip(),
        "horizon_days": horizon_days
    }

    if target_date is not None:

        initial_state["target_date"] = target_date

    final_state = agent_graph.invoke(
        initial_state
    )

    return {
        **final_state,
        "historical_demo": True,
        "execution_time_ms": round(
            (time.perf_counter() - start)
            * 1000, 2
        )
    }
