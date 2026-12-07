
from backend.services.database import get_connection


def clean_orders(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.orders AS

        SELECT
            order_id,
            customer_id,

            LOWER(TRIM(order_status)) AS order_status,

            CAST(
                order_purchase_timestamp AS TIMESTAMP
            ) AS purchase_timestamp,

            CAST(
                order_approved_at AS TIMESTAMP
            ) AS approved_timestamp,

            CAST(
                order_delivered_carrier_date AS TIMESTAMP
            ) AS carrier_delivery_timestamp,

            CAST(
                order_delivered_customer_date AS TIMESTAMP
            ) AS customer_delivery_timestamp,

            CAST(
                order_estimated_delivery_date AS TIMESTAMP
            ) AS estimated_delivery_timestamp,

            CAST(
                order_purchase_timestamp AS DATE
            ) AS order_date,

            CASE
                WHEN order_status = 'delivered'
                    AND order_delivered_customer_date IS NULL
                THEN TRUE
                ELSE FALSE
            END AS missing_delivery_date,

            CASE
                WHEN order_status = 'delivered'
                    AND order_delivered_customer_date IS NOT NULL
                    AND order_purchase_timestamp IS NOT NULL
                    AND order_delivered_customer_date
                        >= order_purchase_timestamp
                THEN TRUE
                ELSE FALSE
            END AS valid_delivery_record,

            CASE
                WHEN order_status = 'delivered'
                    AND order_delivered_customer_date
                        >= order_purchase_timestamp
                THEN DATE_DIFF(
                    'second',
                    order_purchase_timestamp,
                    order_delivered_customer_date
                ) / 86400.0
                ELSE NULL
            END AS delivery_days,

            CASE
                WHEN order_status = 'delivered'
                    AND order_delivered_customer_date
                        >= order_purchase_timestamp
                    AND order_estimated_delivery_date IS NOT NULL
                THEN DATE_DIFF(
                    'day',
                    CAST(order_estimated_delivery_date AS DATE),
                    CAST(order_delivered_customer_date AS DATE)
                )
                ELSE NULL
            END AS delivery_delay_days

        FROM raw.orders
        """
    )

    print("Cleaned orders table created.")


def clean_customers(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.customers AS

        SELECT
            customer_id,
            customer_unique_id,

            LPAD(
                CAST(customer_zip_code_prefix AS VARCHAR),
                5,
                '0'
            ) AS zip_code,

            LOWER(TRIM(customer_city)) AS city,

            UPPER(TRIM(customer_state)) AS state

        FROM raw.customers
        """
    )

    print("Cleaned customers table created.")


def clean_products(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.products AS

        SELECT
            p.product_id,

            COALESCE(
                p.product_category_name,
                'unknown'
            ) AS category_original,

            COALESCE(
                t.product_category_name_english,
                p.product_category_name,
                'unknown'
            ) AS category,

            p.product_weight_g,
            p.product_length_cm,
            p.product_height_cm,
            p.product_width_cm,

            CASE
                WHEN p.product_category_name IS NULL
                THEN TRUE
                ELSE FALSE
            END AS missing_category

        FROM raw.products AS p

        LEFT JOIN raw.category_translation AS t

            ON p.product_category_name
                = t.product_category_name
        """
    )

    print("Cleaned products table created.")


def clean_order_items(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.order_items AS

        SELECT
            order_id,
            order_item_id,
            product_id,
            seller_id,

            CAST(
                shipping_limit_date AS TIMESTAMP
            ) AS shipping_limit_timestamp,

            CAST(price AS DECIMAL(18, 2)) AS price,

            CAST(
                freight_value AS DECIMAL(18, 2)
            ) AS freight_value,

            CAST(price AS DECIMAL(18, 2))
                + CAST(
                    freight_value AS DECIMAL(18, 2)
                ) AS total_item_value

        FROM raw.order_items
        """
    )

    print("Cleaned order items table created.")


def clean_payments(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.payments AS

        SELECT
            order_id,
            payment_sequential,

            LOWER(
                TRIM(payment_type)
            ) AS payment_type,

            payment_installments,

            CAST(
                payment_value AS DECIMAL(18, 2)
            ) AS payment_value

        FROM raw.payments
        """
    )

    print("Cleaned payments table created.")


def clean_reviews(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.reviews AS

        SELECT DISTINCT
            review_id,
            order_id,
            review_score,
            review_comment_title,
            review_comment_message,

            CAST(
                review_creation_date AS TIMESTAMP
            ) AS review_created_at,

            CAST(
                review_answer_timestamp AS TIMESTAMP
            ) AS review_answered_at

        FROM raw.reviews

        WHERE review_score BETWEEN 1 AND 5
        """
    )

    print("Cleaned reviews table created.")


def clean_sellers(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.sellers AS

        SELECT
            seller_id,

            LPAD(
                CAST(seller_zip_code_prefix AS VARCHAR),
                5,
                '0'
            ) AS zip_code,

            LOWER(TRIM(seller_city)) AS city,

            UPPER(TRIM(seller_state)) AS state

        FROM raw.sellers
        """
    )

    print("Cleaned sellers table created.")


def clean_geolocation(conn):

    conn.execute(
        """
        CREATE OR REPLACE TABLE clean.geolocation AS

        WITH unique_locations AS (

            SELECT DISTINCT
                geolocation_zip_code_prefix,
                geolocation_lat,
                geolocation_lng

            FROM raw.geolocation

            WHERE geolocation_lat BETWEEN -90 AND 90
                AND geolocation_lng BETWEEN -180 AND 180
                AND geolocation_zip_code_prefix IS NOT NULL

        )

        SELECT
            LPAD(
                CAST(
                    geolocation_zip_code_prefix AS VARCHAR
                ),
                5,
                '0'
            ) AS zip_code,

            MEDIAN(geolocation_lat) AS latitude,

            MEDIAN(geolocation_lng) AS longitude,

            COUNT(*) AS location_observations

        FROM unique_locations

        GROUP BY geolocation_zip_code_prefix
        """
    )

    print("Cleaned geolocation table created.")


def run_preprocessing():

    print("\nStarting Silver layer preprocessing...\n")

    with get_connection(read_only=False) as conn:

        conn.execute("BEGIN TRANSACTION")

        try:

            conn.execute(
                "CREATE SCHEMA IF NOT EXISTS clean"
            )

            clean_orders(conn)

            clean_customers(conn)

            clean_products(conn)

            clean_order_items(conn)

            clean_payments(conn)

            clean_reviews(conn)

            clean_sellers(conn)

            clean_geolocation(conn)

            conn.execute("COMMIT")

        except Exception:

            conn.execute("ROLLBACK")

            print("Preprocessing failed. Changes rolled back.")

            raise

    print("\nSilver layer created successfully.")


if __name__ == "__main__":

    run_preprocessing()
