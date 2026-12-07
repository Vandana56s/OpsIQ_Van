
from backend.services.database import get_connection


def create_order_summary(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW analytics.order_summary AS

        WITH item_summary AS (

            SELECT
                order_id,
                COUNT(*) AS item_count,
                COUNT(DISTINCT product_id) AS unique_products,
                COUNT(DISTINCT seller_id) AS unique_sellers,
                SUM(price) AS merchandise_value,
                SUM(freight_value) AS freight_value,
                SUM(total_item_value) AS total_order_value

            FROM clean.order_items

            GROUP BY order_id

        ),

        payment_summary AS (

            SELECT
                order_id,
                COUNT(*) AS payment_count,
                SUM(payment_value) AS total_payment

            FROM clean.payments

            GROUP BY order_id

        ),

        review_summary AS (

            SELECT
                order_id,
                COUNT(*) AS review_count,
                AVG(review_score) AS average_review_score

            FROM clean.reviews

            GROUP BY order_id

        )

        SELECT
            o.order_id,
            o.customer_id,
            c.customer_unique_id,

            o.order_status,
            o.order_date,
            o.purchase_timestamp,

            c.city AS customer_city,
            c.state AS customer_state,

            COALESCE(i.item_count, 0) AS item_count,
            COALESCE(i.unique_products, 0) AS unique_products,
            COALESCE(i.unique_sellers, 0) AS unique_sellers,

            i.merchandise_value,
            i.freight_value,
            i.total_order_value,

            COALESCE(p.payment_count, 0) AS payment_count,
            p.total_payment,

            COALESCE(r.review_count, 0) AS review_count,
            r.average_review_score,

            o.delivery_days,
            o.delivery_delay_days,
            o.valid_delivery_record,
            o.missing_delivery_date,

            o.order_status = 'delivered' AS is_delivered,

            o.order_status = 'canceled' AS is_cancelled,

            CASE
                WHEN o.delivery_delay_days IS NULL
                THEN NULL

                WHEN o.delivery_delay_days > 0
                THEN TRUE

                ELSE FALSE
            END AS is_late_delivery,

            CASE
                WHEN o.order_status = 'delivered'
                THEN i.merchandise_value
                ELSE 0
            END AS delivered_gmv,

            i.order_id IS NULL AS missing_items,

            p.order_id IS NULL AS missing_payment,

            r.order_id IS NULL AS missing_review

        FROM clean.orders AS o

        LEFT JOIN clean.customers AS c
            ON o.customer_id = c.customer_id

        LEFT JOIN item_summary AS i
            ON o.order_id = i.order_id

        LEFT JOIN payment_summary AS p
            ON o.order_id = p.order_id

        LEFT JOIN review_summary AS r
            ON o.order_id = r.order_id
        """
    )

    print("Created analytics.order_summary")

def create_daily_demand(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW analytics.daily_demand AS

        WITH date_bounds AS (

            SELECT
                MIN(order_date) AS start_date,
                MAX(order_date) AS end_date

            FROM analytics.order_summary

        ),

        calendar AS (

            SELECT
                CAST(demand_date AS DATE) AS demand_date

            FROM date_bounds,

            GENERATE_SERIES(
                start_date,
                end_date,
                INTERVAL '1 day'
            ) AS dates(demand_date)

        ),

        daily_orders AS (

            SELECT
                order_date,
                COUNT(*) AS total_orders,

                COUNT(*) FILTER (
                    WHERE is_delivered
                ) AS delivered_orders,

                COUNT(*) FILTER (
                    WHERE is_cancelled
                ) AS cancelled_orders,

                SUM(delivered_gmv) AS gmv

            FROM analytics.order_summary

            GROUP BY order_date

        )

        SELECT
            c.demand_date,

            COALESCE(d.total_orders, 0) AS total_orders,

            COALESCE(
                d.delivered_orders, 0
            ) AS delivered_orders,

            COALESCE(
                d.cancelled_orders, 0
            ) AS cancelled_orders,

            COALESCE(d.gmv, 0) AS gmv

        FROM calendar AS c

        LEFT JOIN daily_orders AS d
            ON c.demand_date = d.order_date

        ORDER BY c.demand_date
        """
    )

    print("Created analytics.daily_demand")


def create_monthly_kpis(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW analytics.monthly_kpis AS

        WITH monthly AS (

            SELECT
                CAST(
                    DATE_TRUNC('month', order_date)
                    AS DATE
                ) AS month,

                COUNT(*) AS total_orders,

                COUNT(*) FILTER (
                    WHERE is_delivered
                ) AS delivered_orders,

                COUNT(*) FILTER (
                    WHERE is_cancelled
                ) AS cancelled_orders,

                SUM(delivered_gmv) AS gmv,

                COUNT(*) FILTER (
                    WHERE is_delivered
                        AND merchandise_value IS NOT NULL
                ) AS delivered_orders_with_items,

                COUNT(DISTINCT customer_unique_id)
                    AS unique_customers,

                ROUND(
                    AVG(delivery_days), 2
                ) AS average_delivery_days,

                ROUND(
                    AVG(average_review_score), 2
                ) AS average_review_score,

                COUNT(*) FILTER (
                    WHERE is_late_delivery = TRUE
                ) AS late_deliveries,

                COUNT(is_late_delivery)
                    AS eligible_delivery_records

            FROM analytics.order_summary

            GROUP BY 1

        )

        SELECT
            *,

            ROUND(
                100.0 * delivered_orders
                / NULLIF(total_orders, 0),
                2
            ) AS delivery_rate,

            ROUND(
                100.0 * cancelled_orders
                / NULLIF(total_orders, 0),
                2
            ) AS cancellation_rate,

            ROUND(
                gmv / NULLIF(
                    delivered_orders_with_items, 0
                ),
                2
            ) AS average_order_value,

            ROUND(
                100.0 * late_deliveries
                / NULLIF(eligible_delivery_records, 0),
                2
            ) AS late_delivery_rate,

            ROUND(
                100.0 * (
                    gmv - LAG(gmv) OVER (
                        ORDER BY month
                    )
                )
                / NULLIF(
                    LAG(gmv) OVER (
                        ORDER BY month
                    ),
                    0
                ),
                2
            ) AS gmv_growth_pct

        FROM monthly

        ORDER BY month
        """
    )

    print("Created analytics.monthly_kpis")


def create_category_performance(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW
            analytics.category_performance AS

        SELECT
            p.category,

            COUNT(DISTINCT i.product_id)
                AS unique_products,

            COUNT(DISTINCT i.order_id)
                AS total_orders,

            COUNT(*) AS total_items,

            COUNT(DISTINCT i.order_id) FILTER (
                WHERE o.order_status = 'delivered'
            ) AS delivered_orders,

            SUM(i.price) FILTER (
                WHERE o.order_status = 'delivered'
            ) AS gmv,

            SUM(i.freight_value) FILTER (
                WHERE o.order_status = 'delivered'
            ) AS total_freight,

            ROUND(
                AVG(i.price) FILTER (
                    WHERE o.order_status = 'delivered'
                ),
                2
            ) AS average_item_price

        FROM clean.order_items AS i

        JOIN clean.products AS p
            ON i.product_id = p.product_id

        JOIN clean.orders AS o
            ON i.order_id = o.order_id

        GROUP BY p.category

        ORDER BY gmv DESC NULLS LAST
        """
    )

    print("Created analytics.category_performance")


def create_regional_performance(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW
            analytics.regional_performance AS

        SELECT
            customer_state,

            COUNT(*) AS total_orders,

            COUNT(DISTINCT customer_unique_id)
                AS unique_customers,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            SUM(delivered_gmv) AS gmv,

            ROUND(
                AVG(delivery_days),
                2
            ) AS average_delivery_days,

            ROUND(
                AVG(average_review_score),
                2
            ) AS average_review_score,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE is_cancelled
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS cancellation_rate,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE is_late_delivery = TRUE
                ) / NULLIF(
                    COUNT(is_late_delivery), 0
                ),
                2
            ) AS late_delivery_rate

        FROM analytics.order_summary

        GROUP BY customer_state

        ORDER BY gmv DESC NULLS LAST
        """
    )

    print("Created analytics.regional_performance")


def create_seller_performance(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW
            analytics.seller_performance AS

        WITH seller_orders AS (

            SELECT
                seller_id,
                order_id,
                COUNT(*) AS item_count,
                SUM(price) AS merchandise_value

            FROM clean.order_items

            GROUP BY seller_id, order_id

        )

        SELECT
            so.seller_id,

            s.city AS seller_city,
            s.state AS seller_state,

            COUNT(*) AS total_orders,

            SUM(so.item_count) AS total_items,

            SUM(so.merchandise_value) FILTER (
                WHERE o.is_delivered
            ) AS gmv,

            ROUND(
                AVG(o.delivery_days),
                2
            ) AS average_delivery_days,

            ROUND(
                AVG(o.average_review_score),
                2
            ) AS average_review_score,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE o.is_cancelled
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS cancellation_rate,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE o.is_late_delivery = TRUE
                ) / NULLIF(
                    COUNT(o.is_late_delivery), 0
                ),
                2
            ) AS late_delivery_rate

        FROM seller_orders AS so

        JOIN clean.sellers AS s
            ON so.seller_id = s.seller_id

        JOIN analytics.order_summary AS o
            ON so.order_id = o.order_id

        GROUP BY
            so.seller_id,
            s.city,
            s.state

        ORDER BY gmv DESC NULLS LAST
        """
    )

    print("Created analytics.seller_performance")


def create_customer_metrics(conn):

    conn.execute(
        """
        CREATE OR REPLACE VIEW
            analytics.customer_metrics AS

        SELECT
            customer_unique_id,

            MIN(order_date) AS first_order_date,

            MAX(order_date) AS last_order_date,

            COUNT(*) AS total_orders,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            SUM(delivered_gmv) AS lifetime_gmv,

            ROUND(
                AVG(average_review_score),
                2
            ) AS average_review_score,

            COUNT(*) > 1 AS is_repeat_customer,

            DATE_DIFF(
                'day',
                MIN(order_date),
                MAX(order_date)
            ) AS customer_lifespan_days

        FROM analytics.order_summary

        WHERE customer_unique_id IS NOT NULL

        GROUP BY customer_unique_id
        """
    )

    print("Created analytics.customer_metrics")


def build_analytics():

    print("\nBuilding Gold analytics layer...\n")

    with get_connection(read_only=False) as conn:

        conn.execute("BEGIN TRANSACTION")

        try:

            conn.execute(
                "CREATE SCHEMA IF NOT EXISTS analytics"
            )

            create_order_summary(conn)

            create_daily_demand(conn)

            create_monthly_kpis(conn)

            create_category_performance(conn)

            create_regional_performance(conn)

            create_seller_performance(conn)

            create_customer_metrics(conn)

            conn.execute("COMMIT")

        except Exception:

            conn.execute("ROLLBACK")

            print("Analytics build failed.")

            raise

    print("\nGold layer created successfully.")


if __name__ == "__main__":

    build_analytics()
