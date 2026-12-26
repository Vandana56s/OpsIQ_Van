
import re

from backend.schemas.agent_state import AgentState

from backend.services.sql_service import (
    answer_sql_question
)

from backend.services.forecast_service import (
    get_forecast_summary
)

from backend.services.grounded_response_service import (
    generate_grounded_business_response
)

from backend.services.rag_service import (
    answer_knowledge_question
)


def error_response(message):

    return {
        "status": "error",
        "answer": message,
        "error": message,
        "result": {}
    }


def sql_node(state: AgentState):

    try:

        result = answer_sql_question(
            state["question"]
        )

        if result["status"] != "success":

            return error_response(
                result.get(
                    "error",
                    "SQL execution failed."
                )
            )

        data = result["result"]

        if data["row_count"] == 0:

            answer = "No matching records were found."

        elif (
            data["row_count"] == 1
            and len(data["columns"]) == 1
        ):

            metric = data["columns"][0]

            value = data["rows"][0][0]

            answer = f"{metric}: {value}"

        else:

            answer = (
                f"Query returned "
                f"{data['row_count']} rows. "
                "See the results table."
            )

        if data.get("truncated"):

            answer += " Results have been truncated."

        return {
            "status": "success",
            "result": result,
            "answer": answer
        }

    except Exception as exc:

        return error_response(str(exc))


def forecast_node(state: AgentState):

    try:

        horizon = state.get("horizon_days", 7)

        result = get_forecast_summary(
            horizon=horizon
        )

        total = result["total_predicted_orders"]

        average = result["average_daily_orders"]

        answer = (
            f"Predicted demand over {horizon} days "
            f"is approximately {total:,.0f} orders, "
            f"averaging {average:,.1f} orders per day.\n\n"
            f"Forecast period: "
            f"{result['forecast_start']} to "
            f"{result['forecast_end']}.\n\n"
            "This is a historical forecasting "
            "demonstration, not a current forecast."
        )

        return {
            "status": result.get("status", "success"),
            "result": result,
            "answer": answer
        }

    except Exception as exc:

        return error_response(str(exc))


def rca_node(state: AgentState):

    try:

        target_date = state.get("target_date")

        if not target_date:

            match = re.search(
                r"\b\d{4}-\d{2}-\d{2}\b",
                state["question"]
            )

            if match:

                target_date = match.group()

        if not target_date:

            return {
                "status": "needs_input",
                "answer": (
                    "Please provide the analysis date "
                    "in YYYY-MM-DD format."
                ),
                "result": {}
            }

        result = generate_grounded_business_response(
            question=state["question"],
            target_date=target_date
        )

        return {
            "status": result.get("status", "success"),
            "result": result,
            "answer": result["answer"]
        }

    except Exception as exc:

        return error_response(str(exc))


def rag_node(state: AgentState):

    try:

        result = answer_knowledge_question(
            state["question"]
        )

        return {
            "status": result["status"],
            "result": result,
            "answer": result["answer"]
        }

    except Exception as exc:

        return error_response(str(exc))


def unknown_node(state: AgentState):

    return {
        "status": "unsupported",
        "result": {},
        "answer": (
            "I can help with historical business KPIs, "
            "demand forecasting, root cause analysis "
            "and OpsIQ knowledge documents. "
            "I cannot reliably answer this question."
        )
    }
