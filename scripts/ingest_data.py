
from config.settings import RAW_DATA_DIR

from backend.services.database import get_connection


# Mapping between database tables and CSV files
TABLE_FILES = {
    "customers": "olist_customers_dataset.csv",

    "orders": "olist_orders_dataset.csv",

    "order_items": "olist_order_items_dataset.csv",

    "payments": "olist_order_payments_dataset.csv",

    "reviews": "olist_order_reviews_dataset.csv",

    "products": "olist_products_dataset.csv",

    "sellers": "olist_sellers_dataset.csv",

    "geolocation": "olist_geolocation_dataset.csv",

    "category_translation":
        "product_category_name_translation.csv",
}


def ingest_data():

    # Validate all required files before ingestion
    missing_files = [
        filename
        for filename in TABLE_FILES.values()
        if not (RAW_DATA_DIR / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing CSV files: {missing_files}"
        )

    with get_connection(read_only=False) as conn:

        conn.execute("BEGIN TRANSACTION")

        try:

            conn.execute(
                "CREATE SCHEMA IF NOT EXISTS raw"
            )

            for table_name, filename in TABLE_FILES.items():

                file_path = RAW_DATA_DIR / filename

                print(f"\nLoading {table_name}...")

                conn.execute(
                    f"""
                    CREATE OR REPLACE TABLE raw.{table_name}
                    AS
                    SELECT *
                    FROM read_csv_auto(
                        ?,
                        header = true,
                        sample_size = -1
                    )
                    """,
                    [str(file_path)],
                )

                row_count = conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM raw.{table_name}
                    """
                ).fetchone()[0]

                print(
                    f"{table_name}: "
                    f"{row_count:,} rows loaded"
                )

            conn.execute("COMMIT")

        except Exception:

            conn.execute("ROLLBACK")

            raise

    print("\nData ingestion completed successfully.")


if __name__ == "__main__":

    ingest_data()
