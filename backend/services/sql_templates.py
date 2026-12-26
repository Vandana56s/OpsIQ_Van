
import re


KPI_TEMPLATES = {

    "total_orders": """
        SELECT COUNT(*) AS total_orders
        FROM analytics.order_summary
    """,

    "total_gmv": """
        SELECT SUM(delivered_gmv) AS total_gmv
        FROM analytics.order_summary
    """,

    "average_delivery_time": """
        SELECT AVG(delivery_days)
            AS average_delivery_days
        FROM analytics.order_summary
    """,

    "cancellation_rate": """
        SELECT
            100.0 * SUM(
                CASE WHEN is_cancelled
                THEN 1 ELSE 0 END
            ) / NULLIF(COUNT(*), 0)
            AS cancellation_rate
        FROM analytics.order_summary
    """,

    "average_order_value": """
        SELECT
            SUM(delivered_gmv) /
            NULLIF(
                COUNT(
                    CASE
                        WHEN is_delivered
                        AND item_count > 0
                        THEN 1
                    END
                ), 0
            ) AS average_order_value
        FROM analytics.order_summary
    """
}


QUESTION_PATTERNS = {

    "total_orders": [
        "how many orders were placed in total",
        "what is the total number of orders",
        "how many orders were placed",
        "total orders",
        "total order count"
    ],

    "total_gmv": [
        "what is the total gmv",
        "what was the total gmv",
        "total gmv",
        "total gross merchandise value"
    ],

    "average_delivery_time": [
        "what is the average delivery time in days",
        "what is the average delivery time",
        "average delivery time"
    ],

    "cancellation_rate": [
        "what is the cancellation rate",
        "what is the overall cancellation rate",
        "cancellation rate"
    ],

    "average_order_value": [
        "what is the average order value",
        "what is the aov",
        "average order value",
        "aov"
    ]
}


def normalize_question(question):

    question = question.lower().strip()

    question = re.sub(
        r"[?!.,]+$", "", question
    )

    return " ".join(question.split())


def match_sql_template(question):

    normalized = normalize_question(question)

    for metric, patterns in QUESTION_PATTERNS.items():

        if normalized in patterns:

            return {
                "metric": metric,
                "sql": KPI_TEMPLATES[metric].strip()
            }

    return None
