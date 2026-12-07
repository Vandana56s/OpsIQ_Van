
from contextlib import contextmanager

import duckdb

from config.settings import (
    DATABASE_PATH,
    DB_MEMORY_LIMIT,
    DB_THREADS,
)


@contextmanager
def get_connection(read_only: bool = True):

    connection = duckdb.connect(
        database=str(DATABASE_PATH),
        read_only=read_only,
        config={
            "memory_limit": DB_MEMORY_LIMIT,
            "threads": str(DB_THREADS),
        },
    )

    try:
        yield connection

    finally:
        connection.close()
