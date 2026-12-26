
import pytest

from backend.services.sql_validator import (
    validate_sql,
    SQLValidationError
)

from backend.services.sql_service import (
    execute_sql
)


def test_valid_select():

    query = """
    SELECT COUNT(*)
    FROM analytics.order_summary
    """

    assert validate_sql(query)


def test_valid_aggregation():

    query = """
    SELECT SUM(delivered_gmv)
    FROM analytics.order_summary
    """

    assert validate_sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE analytics.order_summary",

        "DELETE FROM analytics.order_summary",

        "UPDATE analytics.order_summary SET item_count = 0",

        "SELECT * FROM raw.orders",

        "SELECT * FROM information_schema.tables",

        "SELECT * FROM read_csv_auto('/tmp/private.csv')",

        "SELECT * FROM analytics.order_summary; DROP TABLE orders",

        "SELECT * FROM analytics.order_summary UNION SELECT * FROM raw.orders",

        "SELECT * FROM analytics.order_summary JOIN raw.orders USING(order_id)",

        "SELECT * FROM (SELECT * FROM raw.orders)",

        "SELECT current_setting('enable_external_access') FROM analytics.order_summary",

        "SELECT * FROM other.analytics.order_summary"
    ]
)
def test_unsafe_queries(query):

    with pytest.raises(SQLValidationError):
        validate_sql(query)


def test_total_orders():

    result = execute_sql(
        """
        SELECT COUNT(*) AS total_orders
        FROM analytics.order_summary
        """
    )

    assert result["rows"][0][0] == 99441


def test_row_limit():

    result = execute_sql(
        """
        SELECT order_id
        FROM analytics.order_summary
        """
    )

    assert result["row_count"] == 100

    assert result["truncated"] is True


def test_total_gmv():

    result = execute_sql(
        """
        SELECT SUM(delivered_gmv)
        FROM analytics.order_summary
        """
    )

    assert float(result["rows"][0][0]) == pytest.approx(
        13221498.11,
        abs=0.1
    )


def test_valid_and_condition():

    query = """
    SELECT COUNT(*)
    FROM analytics.order_summary
    WHERE order_date >= '2018-07-01'
    AND order_date < '2018-08-01'
    """

    assert validate_sql(query)


def test_valid_null_condition():

    query = """
    SELECT AVG(delivery_days)
    FROM analytics.order_summary
    WHERE delivery_days IS NOT NULL
    """

    assert validate_sql(query)


from backend.services.sql_templates import (
    match_sql_template
)

from backend.services.sql_service import (
    answer_sql_question
)


def test_total_orders_template():

    result = answer_sql_question(
        "How many orders were placed in total?"
    )

    assert result["status"] == "success"

    assert result["generation_method"] == "kpi_template"

    assert result["result"]["rows"][0][0] == 99441


def test_total_gmv_template():

    result = answer_sql_question(
        "What is the total GMV?"
    )

    assert result["status"] == "success"

    assert float(
        result["result"]["rows"][0][0]
    ) == pytest.approx(13221498.11, abs=0.1)


def test_date_filter_not_matched():

    assert match_sql_template(
        "How many orders were placed in July 2018?"
    ) is None


def test_unknown_question_not_matched():

    assert match_sql_template(
        "Which categories have the highest GMV?"
    ) is None


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is the cancellation rate?", 0.6285),
        ("What is the average order value?", 137.04),
        ("What is the average delivery time?", 12.5582)
    ]
)
def test_other_kpi_templates(question, expected):

    result = answer_sql_question(question)

    assert result["status"] == "success"

    assert float(
        result["result"]["rows"][0][0]
    ) == pytest.approx(expected, abs=0.02)
