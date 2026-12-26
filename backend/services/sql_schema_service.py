
from functools import lru_cache

from config.sql_config import (
    SQL_ALLOWED_VIEWS
)

from backend.services.database import (
    get_connection
)


@lru_cache(maxsize=1)
def get_database_schema():

    schema = {}

    with get_connection(read_only=True) as conn:

        for view in SQL_ALLOWED_VIEWS:

            columns = conn.execute(
                f"DESCRIBE {view}"
            ).fetchall()

            schema[view] = [
                {
                    "column": row[0],
                    "type": row[1]
                }
                for row in columns
            ]

    return schema


def get_schema_context():

    schema = get_database_schema()

    sections = []

    for view, columns in schema.items():

        column_text = ", ".join(
            f"{column['column']} "
            f"({column['type']})"
            for column in columns
        )

        sections.append(
            f"View: {view}\n"
            f"Columns: {column_text}"
        )

    return "\n\n".join(sections)
