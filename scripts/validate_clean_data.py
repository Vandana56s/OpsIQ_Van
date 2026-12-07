
from backend.services.database import get_connection


def validate_clean_data():

    with get_connection() as conn:

        tables = [
            "orders",
            "customers",
            "products",
            "order_items",
            "payments",
            "reviews",
            "sellers",
            "geolocation",
        ]

        print("\nRAW VS CLEAN TABLE COMPARISON\n")

        for table in tables:

            raw_count = conn.execute(
                f"SELECT COUNT(*) FROM raw.{table}"
            ).fetchone()[0]

            clean_count = conn.execute(
                f"SELECT COUNT(*) FROM clean.{table}"
            ).fetchone()[0]

            print(
                f"{table:15} | "
                f"Raw: {raw_count:>10,} | "
                f"Clean: {clean_count:>10,}"
            )

        delivery_quality = conn.execute(
            """
            SELECT
                COUNT(*) AS total_orders,

                COUNT(*) FILTER (
                    WHERE order_status = 'delivered'
                ) AS delivered_orders,

                COUNT(*) FILTER (
                    WHERE missing_delivery_date
                ) AS missing_delivery_dates,

                COUNT(*) FILTER (
                    WHERE valid_delivery_record
                ) AS valid_delivery_records,

                ROUND(
                    AVG(delivery_days),
                    2
                ) AS average_delivery_days

            FROM clean.orders
            """
        ).df()

        print("\nDELIVERY QUALITY SUMMARY\n")

        print(
            delivery_quality.to_string(index=False)
        )

        category_quality = conn.execute(
            """
            SELECT
                COUNT(*) AS total_products,

                COUNT(*) FILTER (
                    WHERE missing_category
                ) AS missing_categories,

                COUNT(*) FILTER (
                    WHERE category = 'unknown'
                ) AS unknown_categories

            FROM clean.products
            """
        ).df()

        print("\nPRODUCT CATEGORY QUALITY\n")

        print(
            category_quality.to_string(index=False)
        )


if __name__ == "__main__":

    validate_clean_data()
