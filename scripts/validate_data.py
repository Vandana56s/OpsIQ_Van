
from backend.services.database import get_connection


def validate_database():

    with get_connection() as conn:

        tables = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'raw'
            ORDER BY table_name
            """
        ).fetchall()

        print(f"Total tables: {len(tables)}")

        for (table_name,) in tables:

            print("\n" + "=" * 60)

            print(f"TABLE: {table_name}")

            row_count = conn.execute(
                f"""
                SELECT COUNT(*)
                FROM raw.{table_name}
                """
            ).fetchone()[0]

            print(f"Total rows: {row_count:,}")

            schema = conn.execute(
                f"DESCRIBE raw.{table_name}"
            ).df()

            print("\nColumn information:")

            print(
                schema[
                    ["column_name", "column_type"]
                ].to_string(index=False)
            )

        print("\nOrder status distribution:")

        status_distribution = conn.execute(
            """
            SELECT
                order_status,
                COUNT(*) AS total_orders
            FROM raw.orders
            GROUP BY order_status
            ORDER BY total_orders DESC
            """
        ).df()

        print(
            status_distribution.to_string(index=False)
        )

        print("\nOrder purchase date range:")

        date_range = conn.execute(
            """
            SELECT
                MIN(order_purchase_timestamp) AS start_date,
                MAX(order_purchase_timestamp) AS end_date
            FROM raw.orders
            """
        ).df()

        print(date_range.to_string(index=False))


if __name__ == "__main__":

    validate_database()
