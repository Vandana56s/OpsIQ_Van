import json
import re

import sqlglot

from sqlglot import exp

from backend.services.database import get_connection

def evaluate_exact(response, expected):
    """
    Compare a generated response against
    an exact expected answer.
    """

    return response.strip() == expected.strip()

def evaluate_contains_all(response, expected):
    """
    Check whether all required values
    appear in the generated response.
    """

    response = response.lower()

    return all(
        str(value).lower() in response
        for value in expected
    )

def evaluate_json(response, expected):
    """
    Validate JSON structure, keys,
    values and data types.
    """

    try:
        parsed = json.loads(response)

    except json.JSONDecodeError:
        return False

    if not isinstance(parsed, dict):
        return False

    if parsed.keys() != expected.keys():
        return False

    return all(
        type(parsed[key]) is type(expected[key])
        and parsed[key] == expected[key]
        for key in expected
    )

def extract_sql(response):
    """
    Extract SQL from a plain-text response
    or a Markdown code block.
    """

    response = response.strip()

    match = re.fullmatch(
        r"```(?:sql)?\s*(.*?)\s*```",
        response,
        flags=re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    return response


def validate_benchmark_sql(sql):
    """
    Allow only restricted COUNT queries
    against analytics.order_summary.
    """

    try:
        statements = sqlglot.parse(
            sql,
            read="duckdb"
        )

    except sqlglot.errors.ParseError:
        return False

    # Allow exactly one SQL statement.
    if len(statements) != 1:
        return False

    query = statements[0]

    # Only allow SELECT statements.
    if not isinstance(query, exp.Select):
        return False

    # Find all referenced tables.
    tables = list(query.find_all(exp.Table))

    if len(tables) != 1:
        return False

    table = tables[0]

    # Restrict database table access.
    if (
        table.name.lower() != "order_summary"
        or table.db.lower() != "analytics"
        or table.catalog
        or not isinstance(table.this, exp.Identifier)
    ):
        return False

    # Allow exactly one aggregate expression.
    if len(query.expressions) != 1:
        return False

    projection = query.expressions[0]

    if isinstance(projection, exp.Alias):
        projection = projection.this

    if not isinstance(projection, exp.Count):
        return False

    # Allow only known SQL expression types.
    allowed_nodes = (
        exp.Select,
        exp.From,
        exp.Table,
        exp.Identifier,
        exp.Column,
        exp.Count,
        exp.Star,
        exp.Where,
        exp.EQ,
        exp.Literal,
        exp.Alias,
        exp.TableAlias,
    )

    if not all(
        isinstance(node, allowed_nodes)
        for node in query.walk()
    ):
        return False

    # Restrict accessible columns.
    allowed_columns = {
        "order_id",
        "order_status"
    }

    for column in query.find_all(exp.Column):
        if column.name.lower() not in allowed_columns:
            return False

    return True

def evaluate_sql(response, expected_sql):
    """
    Compare generated SQL results against
    the ground-truth SQL results.
    """

    generated_sql = extract_sql(response)

    if not validate_benchmark_sql(generated_sql):
        return False

    if not validate_benchmark_sql(expected_sql):
        return False

    try:
        with get_connection(read_only=True) as conn:

            conn.execute(
                "SET enable_external_access = false"
            )

            actual = conn.execute(
                generated_sql
            ).fetchall()

            expected = conn.execute(
                expected_sql
            ).fetchall()

        return actual == expected

    except Exception as exc:

        print(
            f"SQL evaluation error: {exc}"
        )

        return False

def evaluate_response(case, response):
    """
    Select the appropriate evaluation
    method for a benchmark question.
    """

    evaluation_type = case["evaluation_type"]

    if evaluation_type == "exact":

        return evaluate_exact(
            response,
            case["expected"]
        )

    if evaluation_type == "contains_all":

        return evaluate_contains_all(
            response,
            case["expected"]
        )

    if evaluation_type == "json_exact":

        return evaluate_json(
            response,
            case["expected"]
        )

    if evaluation_type == "sql_result":

        return evaluate_sql(
            response,
            case["expected_sql"]
        )

    raise ValueError(
        f"Unknown evaluation type: {evaluation_type}"
    )