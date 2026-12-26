
import sqlglot

from sqlglot import exp
from sqlglot.errors import ParseError

from config.sql_config import (
    SQL_DIALECT,
    SQL_ALLOWED_VIEWS,
    SQL_MAX_QUERY_LENGTH
)


class SQLValidationError(ValueError):
    pass


# Restrict functions to common analytical operations.

ALLOWED_FUNCTIONS = {
    "COUNT", "SUM", "AVG", "MIN", "MAX",
    "ROUND", "ABS", "COALESCE", "NULLIF",
    "CAST", "TRY_CAST", "DATE_TRUNC",
    "EXTRACT", "YEAR", "MONTH", "DAY",
    "LOWER", "UPPER", "LENGTH",
    "CASE", "IF", "BETWEEN",
    "RANK", "DENSE_RANK", "ROW_NUMBER",

    # Logical and comparison expressions
    "AND", "OR", "NOT",
    "IS", "IN", "LIKE", "ILIKE",

    # Date expressions used by SQLGlot
    "TIMESTAMP_TRUNC",
    "DATE",
    "STR_TO_DATE",
    "TIME_TO_STR"
}


def validate_sql(query):

    if not isinstance(query, str) or not query.strip():
        raise SQLValidationError("Empty SQL query.")

    if len(query) > SQL_MAX_QUERY_LENGTH:
        raise SQLValidationError("SQL query is too long.")

    try:
        statements = sqlglot.parse(
            query,
            read=SQL_DIALECT
        )

    except ParseError as exc:
        raise SQLValidationError(
            "Invalid SQL syntax."
        ) from exc

    if len(statements) != 1:
        raise SQLValidationError(
            "Only one SQL statement is allowed."
        )

    tree = statements[0]

    if not isinstance(tree, exp.Select):
        raise SQLValidationError(
            "Only SELECT queries are allowed."
        )

    # Keep the initial portfolio implementation simple.
    if tree.find(exp.CTE):
        raise SQLValidationError(
            "CTEs are not supported."
        )

    if tree.find(exp.Subquery):
        raise SQLValidationError(
            "Subqueries are not supported."
        )

    if tree.find(exp.Join):
        raise SQLValidationError(
            "Joins are not supported."
        )

    if tree.find(exp.Into):
        raise SQLValidationError(
            "SELECT INTO is not allowed."
        )

    tables = list(tree.find_all(exp.Table))

    if len(tables) != 1:
        raise SQLValidationError(
            "Exactly one analytical view is required."
        )

    for table in tables:

        if not isinstance(table.this, exp.Identifier):
            raise SQLValidationError(
                "Table functions are not allowed."
            )

        if table.catalog:
            raise SQLValidationError(
                "External catalogs are not allowed."
            )

        table_name = (
            f"{table.db}.{table.name}"
        ).lower()

        if table_name not in SQL_ALLOWED_VIEWS:
            raise SQLValidationError(
                f"Unauthorized view: {table_name}"
            )

    for function in tree.find_all(exp.Func):

        if isinstance(function, exp.Anonymous):
            name = function.name.upper()
        else:
            name = function.sql_name().upper()

        if name not in ALLOWED_FUNCTIONS:
            raise SQLValidationError(
                f"Unsupported function: {name}"
            )

    return tree.sql(dialect=SQL_DIALECT)
