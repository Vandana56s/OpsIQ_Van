
from backend.services.database import get_connection


def validate_analytics():

    with get_connection() as conn:

        raw_orders = conn.execute(
            """
            SELECT COUNT(*)
            FROM raw.orders
            """
        ).fetchone()[0]

        summary_orders, unique_orders = conn.execute(
            """
            SELECT
                COUNT(*),
                COUNT(DISTINCT order_id)

            FROM analytics.order_summary
            """
        ).fetchone()

        assert raw_orders == summary_orders, (
            "Order count mismatch"
        )

        assert summary_orders == unique_orders, (
            "Duplicate orders detected"
        )

        print("PASS: One row per order")

        source_gmv = conn.execute(
            """
            SELECT SUM(i.price)

            FROM clean.order_items AS i

            JOIN clean.orders AS o
                ON i.order_id = o.order_id

            WHERE o.order_status = 'delivered'
            """
        ).fetchone()[0]

        analytics_gmv = conn.execute(
            """
            SELECT SUM(delivered_gmv)
            FROM analytics.order_summary
            """
        ).fetchone()[0]

        assert source_gmv == analytics_gmv, (
            "GMV reconciliation failed"
        )

        print("PASS: GMV reconciliation")

        daily_orders = conn.execute(
            """
            SELECT SUM(total_orders)
            FROM analytics.daily_demand
            """
        ).fetchone()[0]

        assert daily_orders == raw_orders, (
            "Daily demand count mismatch"
        )

        print("PASS: Daily demand reconciliation")

        monthly_gmv = conn.execute(
            """
            SELECT SUM(gmv)
            FROM analytics.monthly_kpis
            """
        ).fetchone()[0]

        assert monthly_gmv == analytics_gmv, (
            "Monthly GMV mismatch"
        )

        print("PASS: Monthly GMV reconciliation")

        category_gmv = conn.execute(
            """
            SELECT SUM(gmv)
            FROM analytics.category_performance
            """
        ).fetchone()[0]

        assert category_gmv == analytics_gmv, (
            "Category GMV mismatch"
        )

        print("PASS: Category GMV reconciliation")

        print("\nBUSINESS KPI SUMMARY\n")

        kpis = conn.execute(
            """
            SELECT
                COUNT(*) AS total_orders,

                COUNT(*) FILTER (
                    WHERE is_delivered
                ) AS delivered_orders,

                COUNT(*) FILTER (
                    WHERE is_cancelled
                ) AS cancelled_orders,

                ROUND(
                    SUM(delivered_gmv),
                    2
                ) AS total_gmv,

                ROUND(
                    100.0 * COUNT(*) FILTER (
                        WHERE is_cancelled
                    ) / COUNT(*),
                    2
                ) AS cancellation_rate,

                ROUND(
                    AVG(delivery_days),
                    2
                ) AS average_delivery_days,

                ROUND(
                    AVG(average_review_score),
                    2
                ) AS average_review_score

            FROM analytics.order_summary
            """
        ).df()

        print(kpis.to_string(index=False))

        print("\nTOP 5 PRODUCT CATEGORIES\n")

        print(
            conn.execute(
                """
                SELECT
                    category,
                    total_orders,
                    gmv

                FROM analytics.category_performance

                ORDER BY gmv DESC NULLS LAST

                LIMIT 5
                """
            ).df().to_string(index=False)
        )

        print("\nLATEST MONTHLY KPIS\n")

        print(
            conn.execute(
                """
                SELECT
                    month,
                    total_orders,
                    gmv,
                    cancellation_rate,
                    gmv_growth_pct

                FROM analytics.monthly_kpis

                ORDER BY month DESC

                LIMIT 6
                """
            ).df().to_string(index=False)
        )

    print("\nAll analytics validation checks passed.")


if __name__ == "__main__":

    validate_analytics()
