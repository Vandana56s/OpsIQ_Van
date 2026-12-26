
from fastapi import FastAPI, HTTPException

from backend.schemas.api_schemas import (
    ChatRequest
)

from backend.workflows.agent_graph import (
    run_agent
)

from backend.services.database import (
    get_connection
)


app = FastAPI(
    title="OpsIQ API",
    description=(
        "Agentic AI Business Intelligence "
        "and Decision Support Platform"
    ),
    version="1.0.0"
)


@app.get("/")
def root():

    return {
        "application": "OpsIQ",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
def health():

    try:

        with get_connection(read_only=True) as conn:

            conn.execute("SELECT 1").fetchone()

        return {
            "status": "healthy",
            "database": "connected"
        }

    except Exception:

        raise HTTPException(
            status_code=503,
            detail="Database unavailable."
        )


@app.post("/api/chat")
def chat(request: ChatRequest):

    try:

        result = run_agent(
            question=request.question,
            target_date=(
                request.target_date.isoformat()
                if request.target_date
                else None
            ),
            horizon_days=request.horizon_days
        )

        return result

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed."
        )


@app.get("/api/kpis")
def get_kpis():

    query = """
        SELECT
            COUNT(*) AS total_orders,

            SUM(delivered_gmv) AS total_gmv,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            100.0 * COUNT(*) FILTER (
                WHERE is_cancelled
            ) / NULLIF(COUNT(*), 0)
                AS cancellation_rate,

            AVG(delivery_days)
                AS average_delivery_days,

            SUM(delivered_gmv) /
            NULLIF(
                COUNT(*) FILTER (
                    WHERE is_delivered
                    AND item_count > 0
                ), 0
            ) AS average_order_value

        FROM analytics.order_summary
    """

    with get_connection(read_only=True) as conn:

        row = conn.execute(query).fetchone()

    return {
        "total_orders": int(row[0]),
        "total_gmv": round(float(row[1]), 2),
        "delivered_orders": int(row[2]),
        "cancellation_rate": round(float(row[3]), 2),
        "average_delivery_days": round(float(row[4]), 2),
        "average_order_value": round(float(row[5]), 2),
        "currency": "BRL",
        "historical_demo": True
    }


@app.get("/api/dashboard")
def get_dashboard():

    queries = {

        "monthly": """
            SELECT
                month,
                total_orders,
                gmv
            FROM analytics.monthly_kpis
            ORDER BY month
        """,

        "categories": """
            SELECT category, gmv
            FROM analytics.category_performance
            ORDER BY gmv DESC
            LIMIT 10
        """,

        "regions": """
            SELECT customer_state, gmv
            FROM analytics.regional_performance
            ORDER BY gmv DESC
            LIMIT 10
        """
    }

    result = {}

    with get_connection(read_only=True) as conn:

        for name, query in queries.items():

            cursor = conn.execute(query)

            columns = [
                column[0]
                for column in cursor.description
            ]

            result[name] = [
                dict(zip(columns, row))
                for row in cursor.fetchall()
            ]

    return result


from fastapi import Query

from backend.services.forecast_service import (
    get_forecast_summary
)


@app.get("/api/forecast")
def get_forecast(
    horizon: int = Query(
        default=7,
        ge=1,
        le=30
    )
):

    return get_forecast_summary(
        horizon=horizon
    )
