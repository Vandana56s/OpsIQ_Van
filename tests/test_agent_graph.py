
import pytest

from backend.workflows.agent_graph import (
    run_agent,
    agent_graph
)

from backend.agents.router import (
    router_node
)

from backend.agents.tool_nodes import (
    unknown_node,
    rca_node
)


def test_graph_exists():

    assert agent_graph is not None


def test_kpi_routing():

    result = router_node({
        "question": "What is the total GMV?"
    })

    assert result["route"] == "SQL"


def test_sql_integration():

    result = run_agent(
        "What is the total GMV?"
    )

    assert result["route"] == "SQL"

    assert result["status"] == "success"

    value = result["result"]["result"]["rows"][0][0]

    assert float(value) == pytest.approx(
        13221498.11,
        abs=0.1
    )


def test_unknown_node():

    result = unknown_node({
        "question": "Unsupported question"
    })

    assert result["status"] == "unsupported"


def test_rca_missing_date():

    result = rca_node({
        "question": "Why did GMV decline?"
    })

    assert result["status"] == "needs_input"


def test_empty_question():

    with pytest.raises(ValueError):

        run_agent("")


@pytest.mark.parametrize("horizon", [0, 31, -1])
def test_invalid_horizon(horizon):

    with pytest.raises(ValueError):

        run_agent(
            "Forecast demand",
            horizon_days=horizon
        )
